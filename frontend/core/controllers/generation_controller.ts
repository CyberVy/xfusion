import { BaseController, LocalForageMap } from "@/infra"
import { consola } from "consola"
import { ApiClient } from "@/core/api"
import { blob_to_data_url, data_url_to_blob } from "../image_blob"
import { settings_controller } from "./settings_controller"
import { model_controller } from "./model_controller"
import type {
    GeneratedImageItem,
    GeneratedImageMeta,
    GenerationBody,
    GenerationProgress,
    GenerationTaskType,
    StreamGenerationEvent
} from "@/core/api"

const logger = consola.withTag("GenerationController")

const ALL_TASK_MODES: readonly GenerationTaskType[] = ["txt2img", "img2img", "inpaint"]

interface StoredGeneratedImage extends GeneratedImageMeta {
    image_blob: Blob
}

interface LegacyStoredGeneratedImage extends GeneratedImageMeta {
    image_base64: string
}

export interface GenerationParams {
    prompt: string
    negative_prompt: string
    guidance: number
    steps: number
    clip_skip: number
    width: number
    height: number
    seed: number | null
    image_count: number
    scheduler: string
    img2img_strength: number
    inpaint_strength: number
    controlnet_scale: number
    canny_low: number
    canny_high: number
}

export interface GenerationStatus {
    is_generating: boolean
    error: string | null
    progress: GenerationProgress | null
}

export interface GenerationInputs {
    mode: GenerationTaskType
    use_controlnet: boolean
    source_image_url: string | null
    mask_image_url: string | null
    control_image_url: string | null
    control_preview_url: string | null
    is_previewing_canny: boolean
    preview_error: string | null
    ip_adapter_image_url: string | null
}

export interface GenerationState {
    params: GenerationParams
    status: GenerationStatus
    inputs: GenerationInputs
    history: GeneratedImageItem[]
    selected_image: GeneratedImageItem | null
}

export const INITIAL_GENERATION_PARAMS: GenerationParams = {
    prompt: "",
    negative_prompt: "bad hands, low resolution, blurry, distorted, disfigured, text, watermark",
    guidance: 7.0,
    steps: 25,
    clip_skip: 0,
    width: 1024,
    height: 1024,
    seed: null,
    image_count: 1,
    scheduler: "DPM++ 2M KARRAS",
    img2img_strength: 0.75,
    inpaint_strength: 0.8,
    controlnet_scale: 0.5,
    canny_low: 100,
    canny_high: 200
}

const INITIAL_GENERATION_STATUS: GenerationStatus = {
    is_generating: false,
    error: null,
    progress: null
}

const INITIAL_GENERATION_INPUTS: GenerationInputs = {
    mode: "txt2img",
    use_controlnet: false,
    source_image_url: null,
    mask_image_url: null,
    control_image_url: null,
    control_preview_url: null,
    is_previewing_canny: false,
    preview_error: null,
    ip_adapter_image_url: null
}

export const INITIAL_GENERATION_STATE: GenerationState = {
    params: INITIAL_GENERATION_PARAMS,
    status: INITIAL_GENERATION_STATUS,
    inputs: INITIAL_GENERATION_INPUTS,
    history: [],
    selected_image: null
}

function is_same_progress(a: GenerationProgress | null, b: GenerationProgress | null): boolean {
    if (a === b) return true
    if (!a || !b) return false
    return (
        a.active === b.active &&
        a.step === b.step &&
        a.total_steps === b.total_steps &&
        a.image_index === b.image_index &&
        a.image_count === b.image_count
    )
}

export class GenerationController extends BaseController<GenerationState> {
    private history_store = new LocalForageMap<StoredGeneratedImage>("history", "xfusion")
    private current_abort_controller: AbortController | null = null
    private preview_request_id = 0

    private source_blob: Blob | null = null
    private mask_blob: Blob | null = null
    private control_blob: Blob | null = null
    private ip_adapter_blob: Blob | null = null

    constructor() {
        super()
        this._state = {
            params: { ...INITIAL_GENERATION_PARAMS },
            status: { ...INITIAL_GENERATION_STATUS },
            inputs: { ...INITIAL_GENERATION_INPUTS },
            history: [],
            selected_image: null
        }
        this.init().catch((err) => {
            logger.error("Failed to initialize generation controller", err)
        })
    }

    private get api_url(): string {
        return settings_controller.get_value("api_url", "http://localhost:8000")
    }

    private hydrate_item(stored: StoredGeneratedImage): GeneratedImageItem {
        const { image_blob, ...meta } = stored
        return {
            ...meta,
            image_url: URL.createObjectURL(image_blob)
        }
    }

    private replace_blob_url(current_url: string | null, next_blob: Blob | null): string | null {
        if (current_url) URL.revokeObjectURL(current_url)
        return next_blob ? URL.createObjectURL(next_blob) : null
    }

    private set_params_state(partial: Partial<GenerationParams>): void {
        this.update_state({
            params: {
                ...this.state.params,
                ...partial
            }
        })
        this.dispatchEvent(new Event("params_change"))
    }

    private set_status_state(partial: Partial<GenerationStatus>): void {
        this.update_state({
            status: {
                ...this.state.status,
                ...partial
            }
        })
        this.dispatchEvent(new Event("status_change"))
    }

    private set_inputs_state(partial: Partial<GenerationInputs>): void {
        this.update_state({
            inputs: {
                ...this.state.inputs,
                ...partial
            }
        })
        this.dispatchEvent(new Event("inputs_change"))
    }

    private set_history_and_selection(history: GeneratedImageItem[], selected_image: GeneratedImageItem | null): void {
        const selection_changed = selected_image !== this.state.selected_image
        this.update_state({ history, selected_image })
        this.dispatchEvent(new Event("history_change"))
        if (selection_changed) {
            this.dispatchEvent(new Event("selection_change"))
        }
    }

    private resolve_active_mode(): GenerationTaskType {
        const reported_tasks = model_controller.state.system_info?.tasks
        const visible_modes =
            reported_tasks && reported_tasks.length > 0
                ? ALL_TASK_MODES.filter((mode) => reported_tasks.includes(mode))
                : ALL_TASK_MODES
        const current_mode = this.state.inputs.mode
        return visible_modes.includes(current_mode) ? current_mode : (visible_modes[0] ?? "txt2img")
    }

    private resolve_control_blob(mode: GenerationTaskType): Blob | null {
        if (!this.state.inputs.use_controlnet) return null
        return this.control_blob ?? (mode !== "txt2img" ? this.source_blob : null)
    }

    private async init(): Promise<void> {
        const raw_items = (await this.history_store.values()) as (StoredGeneratedImage | LegacyStoredGeneratedImage)[]
        const migrated_entries: [string, StoredGeneratedImage][] = []
        const items: GeneratedImageItem[] = []

        for (const raw of raw_items) {
            let stored: StoredGeneratedImage
            if ("image_blob" in raw && raw.image_blob instanceof Blob) {
                stored = raw
            } else if ("image_base64" in raw && typeof raw.image_base64 === "string") {
                const { image_base64, ...meta } = raw
                stored = {
                    ...meta,
                    image_blob: data_url_to_blob(image_base64)
                }
                migrated_entries.push([stored.id, stored])
            } else {
                continue
            }
            items.push(this.hydrate_item(stored))
        }

        if (migrated_entries.length > 0) {
            await this.history_store.set_batch(migrated_entries)
        }

        items.sort((a, b) => b.created_at - a.created_at)
        this.set_history_and_selection(items, items[0] ?? null)
    }

    public set_params(partial: Partial<GenerationParams>): void {
        this.set_params_state(partial)
    }

    public set_mode(mode: GenerationTaskType): void {
        if (this.state.inputs.mode !== mode) {
            const should_clear_preview =
                !this.control_blob && (this.state.inputs.mode === "txt2img") !== (mode === "txt2img")
            if (should_clear_preview) {
                this.preview_request_id++
                this.set_inputs_state({
                    mode,
                    control_preview_url: this.replace_blob_url(this.state.inputs.control_preview_url, null),
                    is_previewing_canny: false,
                    preview_error: null
                })
            } else {
                this.set_inputs_state({ mode })
            }
        }
        this.clear_error()
    }

    public set_use_controlnet(enabled: boolean): void {
        if (this.state.inputs.use_controlnet === enabled) return
        this.preview_request_id++
        this.set_inputs_state({
            use_controlnet: enabled,
            control_preview_url: this.replace_blob_url(this.state.inputs.control_preview_url, null),
            is_previewing_canny: false,
            preview_error: null
        })
    }

    public set_source_image(blob: Blob | null): void {
        this.source_blob = blob
        this.mask_blob = null
        const clears_preview = !this.control_blob
        if (clears_preview) this.preview_request_id++

        this.set_inputs_state({
            source_image_url: this.replace_blob_url(this.state.inputs.source_image_url, blob),
            mask_image_url: this.replace_blob_url(this.state.inputs.mask_image_url, null),
            ...(clears_preview
                ? {
                      control_preview_url: this.replace_blob_url(this.state.inputs.control_preview_url, null),
                      is_previewing_canny: false,
                      preview_error: null
                  }
                : {})
        })
    }

    public set_mask_image(blob: Blob | null): void {
        this.mask_blob = blob
        this.set_inputs_state({
            mask_image_url: this.replace_blob_url(this.state.inputs.mask_image_url, blob)
        })
    }

    public set_control_image(blob: Blob | null): void {
        this.control_blob = blob
        this.preview_request_id++
        this.set_inputs_state({
            control_image_url: this.replace_blob_url(this.state.inputs.control_image_url, blob),
            control_preview_url: this.replace_blob_url(this.state.inputs.control_preview_url, null),
            is_previewing_canny: false,
            preview_error: null
        })
    }

    public set_ip_adapter_image(blob: Blob | null): void {
        this.ip_adapter_blob = blob
        this.set_inputs_state({
            ip_adapter_image_url: this.replace_blob_url(this.state.inputs.ip_adapter_image_url, blob)
        })
    }

    public async preview_canny(): Promise<void> {
        const mode = this.resolve_active_mode()
        const target_blob = this.resolve_control_blob(mode)
        if (!target_blob) return

        const request_id = ++this.preview_request_id
        this.set_inputs_state({ is_previewing_canny: true, preview_error: null })

        try {
            const image_data_url = await blob_to_data_url(target_blob)
            const { canny_low, canny_high } = this.state.params
            const res = await ApiClient.preview_canny(this.api_url, image_data_url, canny_low, canny_high)
            const preview_blob = data_url_to_blob(res.image_base64)

            if (request_id !== this.preview_request_id) return

            this.set_inputs_state({
                control_preview_url: this.replace_blob_url(this.state.inputs.control_preview_url, preview_blob),
                is_previewing_canny: false
            })
        } catch (err: any) {
            if (request_id !== this.preview_request_id) return
            this.set_inputs_state({
                is_previewing_canny: false,
                preview_error: err.message || "Preview failed"
            })
        }
    }

    public clear_error(): void {
        if (this.state.status.error === null) return
        this.set_status_state({ error: null })
    }

    public cancel_generation(): void {
        if (!this.state.status.is_generating) return
        if (this.current_abort_controller) {
            this.current_abort_controller.abort()
            this.current_abort_controller = null
        }
        ApiClient.cancel_generation(this.api_url).catch(() => undefined)
        this.set_status_state({ is_generating: false, progress: null, error: null })
    }

    public reuse_settings(item: GeneratedImageItem): void {
        this.set_params({
            prompt: item.prompt,
            negative_prompt: item.negative_prompt ?? this.state.params.negative_prompt,
            seed: item.seed,
            ...(item.type === "txt2img" ? { width: item.width, height: item.height } : {})
        })
    }

    public select_image(item: GeneratedImageItem | null): void {
        if (item === this.state.selected_image) return
        this.update_state({ selected_image: item })
        this.dispatchEvent(new Event("selection_change"))
    }

    public async delete_image(id: string): Promise<void> {
        const target = this.state.history.find((item) => item.id === id)
        await this.history_store.delete(id)
        const updated = this.state.history.filter((item) => item.id !== id)
        const selected = this.state.selected_image?.id === id ? (updated[0] ?? null) : this.state.selected_image
        this.set_history_and_selection(updated, selected)
        if (target) {
            URL.revokeObjectURL(target.image_url)
        }
    }

    public async clear_history(): Promise<void> {
        const previous_history = this.state.history
        await this.history_store.clear()
        this.set_history_and_selection([], null)
        for (const item of previous_history) {
            URL.revokeObjectURL(item.image_url)
        }
    }

    public generate(): Promise<void> {
        if (this.state.status.is_generating) return Promise.resolve()

        const mode = this.resolve_active_mode()
        if (mode === "txt2img" && !this.state.params.prompt.trim()) {
            this.set_status_state({ error: "Please enter a prompt" })
            return Promise.resolve()
        }

        const source_blob = mode !== "txt2img" ? this.source_blob : null
        const mask_blob = mode === "inpaint" ? this.mask_blob : null
        const control_blob = this.resolve_control_blob(mode)
        const reference_blob = model_controller.state.system_info?.ip_adapter ? this.ip_adapter_blob : null

        if (mode !== "txt2img" && !source_blob) return Promise.resolve()
        if (mode === "inpaint" && !mask_blob) return Promise.resolve()
        if (this.state.inputs.use_controlnet && !control_blob) return Promise.resolve()

        return this.run_generation(mode, async (api_url, common, signal) => {
            const [source_data, mask_data, control_data, reference_data] = await Promise.all([
                source_blob ? blob_to_data_url(source_blob) : Promise.resolve(null),
                mask_blob ? blob_to_data_url(mask_blob) : Promise.resolve(null),
                control_blob ? blob_to_data_url(control_blob) : Promise.resolve(null),
                reference_blob ? blob_to_data_url(reference_blob) : Promise.resolve(null)
            ])

            const params = this.state.params
            const body: GenerationBody = {
                ...common,
                ...(control_data
                    ? {
                          control_image: control_data,
                          control_scale: params.controlnet_scale,
                          canny_low: params.canny_low,
                          canny_high: params.canny_high
                      }
                    : {}),
                ...(reference_data ? { reference_image: reference_data } : {})
            }

            if (mode === "img2img" && source_data) {
                return ApiClient.generate_img2img_stream(
                    api_url,
                    { ...body, image: source_data, strength: params.img2img_strength },
                    signal
                )
            }
            if (mode === "inpaint" && source_data && mask_data) {
                return ApiClient.generate_inpaint_stream(
                    api_url,
                    { ...body, image: source_data, mask: mask_data, strength: params.inpaint_strength },
                    signal
                )
            }
            return ApiClient.generate_txt2img_stream(api_url, body, signal)
        })
    }

    private common_request_params(): GenerationBody {
        const p = this.state.params
        const schedulers = model_controller.state.system_info?.schedulers ?? []
        return {
            prompt: p.prompt,
            negative_prompt: p.negative_prompt,
            guidance: p.guidance,
            steps: p.steps,
            clip_skip: p.clip_skip,
            width: p.width,
            height: p.height,
            image_count: p.image_count,
            seed: p.seed,
            scheduler: schedulers.includes(p.scheduler) ? p.scheduler : null
        }
    }

    private async run_generation(
        type: GenerationTaskType,
        create_stream: (
            api_url: string,
            common: GenerationBody,
            signal: AbortSignal
        ) => Promise<AsyncGenerator<StreamGenerationEvent, void, unknown>>
    ): Promise<void> {
        const api_url = this.api_url
        const { prompt, negative_prompt, steps, image_count } = this.state.params

        const abort_controller = new AbortController()
        this.current_abort_controller = abort_controller

        this.set_status_state({
            is_generating: true,
            error: null,
            progress: { active: true, step: 0, total_steps: steps, image_index: 0, image_count }
        })

        let is_polling = false
        let poll_timer: number | null = null

        const poll_loop = async () => {
            if (!this.state.status.is_generating || abort_controller.signal.aborted) return
            if (!is_polling) {
                is_polling = true
                try {
                    const timeout_signal = AbortSignal.timeout(5_000)
                    const progress_signal =
                        typeof (AbortSignal as any).any === "function"
                            ? (AbortSignal as any).any([abort_controller.signal, timeout_signal])
                            : abort_controller.signal
                    const progress = await ApiClient.get_progress(api_url, progress_signal)
                    if (
                        this.state.status.is_generating &&
                        !abort_controller.signal.aborted &&
                        !is_same_progress(this.state.status.progress, progress)
                    ) {
                        this.set_status_state({ progress })
                    }
                } catch {
                    // Ignore non-fatal progress poll failures
                } finally {
                    is_polling = false
                }
            }
            if (this.state.status.is_generating && !abort_controller.signal.aborted) {
                poll_timer = window.setTimeout(poll_loop, 600)
            }
        }

        poll_timer = window.setTimeout(poll_loop, 600)

        try {
            const stream = await create_stream(api_url, this.common_request_params(), abort_controller.signal)
            for await (const event of stream) {
                if (abort_controller.signal.aborted) break

                if (event.type === "image") {
                    const img = event.data
                    const stored: StoredGeneratedImage = {
                        id: `img_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
                        image_blob: data_url_to_blob(img.image_base64),
                        seed: img.seed,
                        prompt,
                        negative_prompt,
                        width: img.width,
                        height: img.height,
                        created_at: Date.now(),
                        type,
                        elapsed_seconds: img.elapsed_seconds
                    }
                    await this.history_store.set(stored.id, stored)
                    const item = this.hydrate_item(stored)
                    this.set_history_and_selection([item, ...this.state.history], item)
                } else if (event.type === "progress" && !is_same_progress(this.state.status.progress, event.data)) {
                    this.set_status_state({ progress: event.data })
                }
            }

            this.set_status_state({
                is_generating: false,
                progress: null
            })
        } catch (err: any) {
            if (abort_controller.signal.aborted) {
                this.set_status_state({ is_generating: false, progress: null })
            } else {
                this.set_status_state({
                    is_generating: false,
                    progress: null,
                    error: err.message || "Generation failed"
                })
            }
        } finally {
            if (poll_timer !== null) {
                window.clearTimeout(poll_timer)
            }
            if (this.current_abort_controller === abort_controller) {
                this.current_abort_controller = null
            }
        }
    }
}

export const generation_controller = new GenerationController()
