"use client"

import { Check, ChevronDown, RefreshCw, WandSparkles } from "lucide-react"
import { useState } from "react"
import type { ReactNode } from "react"
import { Button, Range, SectionHeader, Select, Text, TextField, button_effects } from "@/components"
import { useController } from "@/components/hooks"
import { generation_controller, model_controller } from "@/core/controllers"
import type { GenerationTaskType, SystemInfo } from "@/core/api"
import type { GenerationState, ModelState } from "@/core/controllers"
import { ImageSourceInput } from "./ImageSourceInput"
import { MaskPainter } from "./MaskPainter"
import { ResultPanel } from "./ResultPanel"

const MODES: { id: GenerationTaskType; label: string }[] = [
    { id: "txt2img", label: "Text to Image" },
    { id: "img2img", label: "Image to Image" },
    { id: "inpaint", label: "Inpaint" }
]

const SIZE_PRESETS = [
    { label: "1:1", width: 1024, height: 1024 },
    { label: "3:4", width: 896, height: 1152 },
    { label: "4:3", width: 1152, height: 896 },
    { label: "9:16", width: 768, height: 1344 },
    { label: "16:9", width: 1344, height: 768 },
    { label: "512", width: 512, height: 512 }
]

const FIELD_CLASS =
    "w-full rounded-xl bg-ui-fill-subtle border border-ui-border focus:outline-none focus:border-ui-border-strong transition"

const select_status = (s: GenerationState) => s.status
const select_inputs = (s: GenerationState) => s.inputs
const select_mode = (s: GenerationState) => s.inputs.mode
const select_prompt = (s: GenerationState) => s.params.prompt
const select_negative_prompt = (s: GenerationState) => s.params.negative_prompt
const select_controlnet_scale = (s: GenerationState) => s.params.controlnet_scale
const select_canny_low = (s: GenerationState) => s.params.canny_low
const select_canny_high = (s: GenerationState) => s.params.canny_high
const select_img2img_strength = (s: GenerationState) => s.params.img2img_strength
const select_inpaint_strength = (s: GenerationState) => s.params.inpaint_strength
const select_width = (s: GenerationState) => s.params.width
const select_height = (s: GenerationState) => s.params.height
const select_steps = (s: GenerationState) => s.params.steps
const select_guidance = (s: GenerationState) => s.params.guidance
const select_image_count = (s: GenerationState) => s.params.image_count
const select_clip_skip = (s: GenerationState) => s.params.clip_skip
const select_scheduler = (s: GenerationState) => s.params.scheduler
const select_seed = (s: GenerationState) => s.params.seed
const select_system_info = (s: ModelState) => s.system_info

function resolve_workspace_modes(system_info: SystemInfo | null, current_mode: GenerationTaskType) {
    const reported_tasks = system_info?.tasks
    const visible_modes =
        reported_tasks && reported_tasks.length > 0 ? MODES.filter((item) => reported_tasks.includes(item.id)) : MODES
    const selected_mode = visible_modes.some((item) => item.id === current_mode)
        ? current_mode
        : (visible_modes[0]?.id ?? "txt2img")
    return {
        visible_modes,
        selected_mode,
        needs_source: selected_mode !== "txt2img"
    }
}

function snap_dimension(value: number): number {
    const clamped = Math.min(2048, Math.max(512, Math.round(value) || 512))
    return clamped - (clamped % 8)
}

function DimensionInput({
    label,
    value,
    on_commit
}: {
    label: string
    value: number
    on_commit: (value: number) => void
}) {
    const [draft, set_draft] = useState(String(value))
    const [prev_value, set_prev_value] = useState(value)
    if (value !== prev_value) {
        set_prev_value(value)
        set_draft(String(value))
    }

    return (
        <label className="flex items-center gap-2">
            <Text variant="body" tone="secondary" className="w-12">
                {label}
            </Text>
            <input
                type="number"
                min={512}
                max={2048}
                step={8}
                value={draft}
                onChange={(e) => set_draft(e.target.value)}
                onBlur={() => on_commit(snap_dimension(Number(draft)))}
                className={`${FIELD_CLASS} h-10 px-3 text-sm font-mono`}
            />
        </label>
    )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
    return (
        <section className="flex flex-col gap-2.5">
            <SectionHeader title={title} />
            {children}
        </section>
    )
}

type ParamSliderProps = {
    label: string
    value: number
    min: number
    max: number
    step: number
    on_change: (value: number) => void
}

function ParamSlider({ label, value, min, max, step, on_change }: ParamSliderProps) {
    return (
        <label className="flex flex-col gap-1.5 px-0.5">
            <span className="flex justify-between">
                <Text variant="body">{label}</Text>
                <Text variant="body" tone="secondary" mono>
                    {value}
                </Text>
            </span>
            <Range min={min} max={max} step={step} value={value} on_change={on_change} />
        </label>
    )
}

function ControlNetParamSliders() {
    const controlnet_scale = useController(generation_controller, {
        events: ["params_change"],
        selector: select_controlnet_scale
    })
    const canny_low = useController(generation_controller, {
        events: ["params_change"],
        selector: select_canny_low
    })
    const canny_high = useController(generation_controller, {
        events: ["params_change"],
        selector: select_canny_high
    })

    return (
        <>
            <ParamSlider
                label="Control scale"
                value={controlnet_scale}
                min={0}
                max={1}
                step={0.05}
                on_change={(value) => generation_controller.set_params({ controlnet_scale: value })}
            />
            <div className="grid grid-cols-2 gap-3">
                <ParamSlider
                    label="Low threshold"
                    value={canny_low}
                    min={0}
                    max={255}
                    step={5}
                    on_change={(value) => generation_controller.set_params({ canny_low: value })}
                />
                <ParamSlider
                    label="High threshold"
                    value={canny_high}
                    min={0}
                    max={255}
                    step={5}
                    on_change={(value) => generation_controller.set_params({ canny_high: value })}
                />
            </div>
        </>
    )
}

function WorkspaceInputsSection() {
    const inputs = useController(generation_controller, {
        events: ["inputs_change"],
        selector: select_inputs
    })
    const system_info = useController(model_controller, {
        events: ["change"],
        selector: select_system_info
    })

    const { visible_modes, selected_mode, needs_source } = resolve_workspace_modes(system_info, inputs.mode)
    const supports_controlnet = !system_info?.model_version || Boolean(system_info.adapters?.includes("controlnet"))
    const resolved_control_image_url = inputs.use_controlnet
        ? inputs.control_image_url || (needs_source ? inputs.source_image_url : null)
        : null

    return (
        <>
            <div
                className={`grid p-1.5 rounded-full bg-ui-fill-subtle gap-1 ${
                    visible_modes.length <= 1
                        ? "grid-cols-1"
                        : visible_modes.length === 2
                          ? "grid-cols-2"
                          : "grid-cols-3"
                }`}
            >
                {visible_modes.map((item) => (
                    <Button
                        key={item.id}
                        variant="unstyled"
                        shape="pill"
                        motion="glass"
                        aria-pressed={selected_mode === item.id}
                        onClick={() => generation_controller.set_mode(item.id)}
                        className={`h-9 text-xs sm:text-sm font-medium ${
                            selected_mode === item.id
                                ? "bg-ui-surface-elevated text-ui-label-strong shadow-sm"
                                : "text-ui-label-secondary hover:text-ui-label-strong"
                        }`}
                    >
                        {item.label}
                    </Button>
                ))}
            </div>

            {needs_source && (
                <Section title={selected_mode === "inpaint" ? "Source image and mask" : "Source image"}>
                    <ImageSourceInput
                        image_url={inputs.source_image_url}
                        on_change={(blob) => generation_controller.set_source_image(blob)}
                    >
                        {inputs.source_image_url &&
                            (selected_mode === "inpaint" ? (
                                <MaskPainter
                                    key={inputs.source_image_url}
                                    image_url={inputs.source_image_url}
                                    on_mask_change={(blob) => generation_controller.set_mask_image(blob)}
                                />
                            ) : (
                                <img
                                    src={inputs.source_image_url}
                                    alt="Source"
                                    className="max-w-full max-h-[40vh] rounded-xl object-contain"
                                />
                            ))}
                    </ImageSourceInput>
                </Section>
            )}

            <Section title="ControlNet">
                {!supports_controlnet ? (
                    <Text as="p" variant="body" tone="secondary">
                        ControlNet is not available for this model.
                    </Text>
                ) : (
                    <>
                        <Button
                            variant={inputs.use_controlnet ? "primary" : "secondary"}
                            size="auto"
                            shape="pill"
                            motion="glass"
                            aria-pressed={inputs.use_controlnet}
                            onClick={() => generation_controller.set_use_controlnet(!inputs.use_controlnet)}
                            className="h-10 px-4 text-sm font-medium"
                        >
                            {inputs.use_controlnet ? "Control image on" : "Control image off"}
                        </Button>
                        {inputs.use_controlnet && (
                            <>
                                <ImageSourceInput
                                    image_url={inputs.control_image_url}
                                    on_change={(blob) => generation_controller.set_control_image(blob)}
                                >
                                    {inputs.control_image_url && (
                                        <img
                                            src={inputs.control_image_url}
                                            alt="Control"
                                            className="max-w-full max-h-[30vh] rounded-xl object-contain"
                                        />
                                    )}
                                </ImageSourceInput>
                                <Text as="p" variant="caption" tone="tertiary">
                                    {needs_source
                                        ? "Empty uses the source image. The server turns it into a Canny edge map."
                                        : "The server turns this image into a Canny edge map."}
                                </Text>
                                <ControlNetParamSliders />
                                <Button
                                    variant="secondary"
                                    size="auto"
                                    className="h-10 px-4 text-sm font-medium"
                                    onClick={() => generation_controller.preview_canny()}
                                    disabled={!resolved_control_image_url || inputs.is_previewing_canny}
                                >
                                    {inputs.is_previewing_canny ? "Rendering preview" : "Preview edges"}
                                </Button>
                                {inputs.preview_error && (
                                    <Text as="p" variant="caption" className="wrap-break-word">
                                        {inputs.preview_error}
                                    </Text>
                                )}
                                {inputs.control_preview_url && (
                                    <div className="flex justify-center p-3 rounded-2xl bg-ui-fill-subtle">
                                        <img
                                            src={inputs.control_preview_url}
                                            alt="Canny preview"
                                            className="max-w-full max-h-[30vh] rounded-xl object-contain"
                                        />
                                    </div>
                                )}
                            </>
                        )}
                    </>
                )}
            </Section>

            {system_info?.ip_adapter && (
                <Section title="IP-Adapter image">
                    <ImageSourceInput
                        image_url={inputs.ip_adapter_image_url}
                        on_change={(blob) => generation_controller.set_ip_adapter_image(blob)}
                    >
                        {inputs.ip_adapter_image_url && (
                            <img
                                src={inputs.ip_adapter_image_url}
                                alt="IP-Adapter reference"
                                className="max-w-full max-h-[30vh] rounded-xl object-contain"
                            />
                        )}
                    </ImageSourceInput>
                </Section>
            )}
        </>
    )
}

function WorkspacePromptSection() {
    const prompt = useController(generation_controller, {
        events: ["params_change"],
        selector: select_prompt
    })
    const negative_prompt = useController(generation_controller, {
        events: ["params_change"],
        selector: select_negative_prompt
    })
    const mode = useController(generation_controller, {
        events: ["inputs_change"],
        selector: select_mode
    })
    const system_info = useController(model_controller, {
        events: ["change"],
        selector: select_system_info
    })

    const { selected_mode } = resolve_workspace_modes(system_info, mode)
    const supports_negative_prompt = system_info?.accepts_negative_prompt !== false

    return (
        <Section title="Prompt">
            <textarea
                value={prompt}
                onChange={(e) => generation_controller.set_params({ prompt: e.target.value })}
                placeholder={
                    selected_mode === "inpaint"
                        ? "Describe what should appear in the painted area"
                        : "Describe the image you want"
                }
                rows={4}
                className={`${FIELD_CLASS} p-3.5 text-sm leading-relaxed resize-y`}
            />
            {supports_negative_prompt && (
                <textarea
                    value={negative_prompt}
                    onChange={(e) => generation_controller.set_params({ negative_prompt: e.target.value })}
                    placeholder="Negative prompt"
                    rows={2}
                    className={`${FIELD_CLASS} p-3 text-xs leading-relaxed text-ui-label-secondary resize-y`}
                />
            )}
        </Section>
    )
}

function WorkspaceGenerateSection() {
    const status = useController(generation_controller, {
        events: ["status_change"],
        selector: select_status
    })
    const inputs = useController(generation_controller, {
        events: ["inputs_change"],
        selector: select_inputs
    })
    const system_info = useController(model_controller, {
        events: ["change"],
        selector: select_system_info
    })

    const { selected_mode, needs_source } = resolve_workspace_modes(system_info, inputs.mode)
    const resolved_control_image_url = inputs.use_controlnet
        ? inputs.control_image_url || (needs_source ? inputs.source_image_url : null)
        : null
    const can_generate =
        !status.is_generating &&
        (!needs_source || inputs.source_image_url !== null) &&
        (selected_mode !== "inpaint" || inputs.mask_image_url !== null) &&
        (!inputs.use_controlnet || resolved_control_image_url !== null)

    let generate_hint: string | null = null
    if (needs_source && !inputs.source_image_url) generate_hint = "Add a source image to continue"
    else if (selected_mode === "inpaint" && !inputs.mask_image_url) {
        generate_hint = "Paint over the area you want to change"
    } else if (inputs.use_controlnet && !resolved_control_image_url) {
        generate_hint = "Add a control image to continue"
    }

    return (
        <div className="flex flex-col gap-2">
            {status.is_generating ? (
                <div className="flex gap-2 w-full">
                    <div className="flex-1 h-12 rounded-2xl bg-ui-fill-active text-ui-label-secondary flex items-center justify-center gap-2">
                        <RefreshCw width={16} height={16} className="animate-spin" />
                        <Text variant="body" weight="medium" tone="inherit">
                            {status.progress?.active
                                ? `Step ${status.progress.step}/${status.progress.total_steps}`
                                : "Generating..."}
                        </Text>
                    </div>
                    <Button
                        variant="secondary"
                        size="auto"
                        shape="none"
                        className="h-12 px-5 rounded-2xl text-sm font-medium shrink-0"
                        onClick={() => generation_controller.cancel_generation()}
                        title="Cancel current generation"
                    >
                        Cancel
                    </Button>
                </div>
            ) : (
                <Button
                    variant="primary"
                    size="auto"
                    shape="none"
                    motion="rubber"
                    className="w-full h-12 rounded-2xl text-sm font-semibold"
                    onClick={() => generation_controller.generate()}
                    disabled={!can_generate}
                >
                    <span className="flex items-center gap-2">
                        <WandSparkles width={18} height={18} />
                        Generate
                    </span>
                </Button>
            )}
            {generate_hint && !status.is_generating && (
                <Text as="p" variant="caption" tone="tertiary" align="center">
                    {generate_hint}
                </Text>
            )}
            {status.error && (
                <Text
                    as="p"
                    variant="caption"
                    className="p-3 rounded-xl leading-relaxed bg-ui-fill-subtle border border-ui-border-hover wrap-break-word"
                >
                    {status.error}
                </Text>
            )}
        </div>
    )
}

function StrengthSection() {
    const mode = useController(generation_controller, {
        events: ["inputs_change"],
        selector: select_mode
    })
    const system_info = useController(model_controller, {
        events: ["change"],
        selector: select_system_info
    })
    const img2img_strength = useController(generation_controller, {
        events: ["params_change"],
        selector: select_img2img_strength
    })
    const inpaint_strength = useController(generation_controller, {
        events: ["params_change"],
        selector: select_inpaint_strength
    })

    const { selected_mode } = resolve_workspace_modes(system_info, mode)
    if (selected_mode === "txt2img") return null

    return (
        <Section title="Strength">
            <ParamSlider
                label={selected_mode === "inpaint" ? "Inpaint strength" : "Denoising strength"}
                value={selected_mode === "inpaint" ? inpaint_strength : img2img_strength}
                min={0.05}
                max={1}
                step={0.05}
                on_change={(value) =>
                    generation_controller.set_params(
                        selected_mode === "inpaint" ? { inpaint_strength: value } : { img2img_strength: value }
                    )
                }
            />
            <Text as="p" variant="caption" tone="tertiary">
                Lower keeps more of the source. The source aspect is kept, and these dimensions set the pixel budget.
            </Text>
        </Section>
    )
}

function SizeSection() {
    const width = useController(generation_controller, {
        events: ["params_change"],
        selector: select_width
    })
    const height = useController(generation_controller, {
        events: ["params_change"],
        selector: select_height
    })

    return (
        <Section title="Size">
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
                {SIZE_PRESETS.map((item) => {
                    const active = width === item.width && height === item.height
                    return (
                        <Button
                            key={item.label}
                            variant={active ? "primary" : "secondary"}
                            size="xs"
                            shape="rounded"
                            aria-pressed={active}
                            onClick={() =>
                                generation_controller.set_params({
                                    width: item.width,
                                    height: item.height
                                })
                            }
                            title={`${item.width} × ${item.height}`}
                            className="h-9 font-mono"
                        >
                            {item.label}
                        </Button>
                    )
                })}
            </div>
            <div className="grid grid-cols-2 gap-2">
                <DimensionInput
                    label="Width"
                    value={width}
                    on_commit={(next_width) => generation_controller.set_params({ width: next_width })}
                />
                <DimensionInput
                    label="Height"
                    value={height}
                    on_commit={(next_height) => generation_controller.set_params({ height: next_height })}
                />
            </div>
        </Section>
    )
}

function SamplingSection() {
    const steps = useController(generation_controller, {
        events: ["params_change"],
        selector: select_steps
    })
    const guidance = useController(generation_controller, {
        events: ["params_change"],
        selector: select_guidance
    })
    const image_count = useController(generation_controller, {
        events: ["params_change"],
        selector: select_image_count
    })
    const clip_skip = useController(generation_controller, {
        events: ["params_change"],
        selector: select_clip_skip
    })
    const scheduler = useController(generation_controller, {
        events: ["params_change"],
        selector: select_scheduler
    })
    const seed = useController(generation_controller, {
        events: ["params_change"],
        selector: select_seed
    })
    const system_info = useController(model_controller, {
        events: ["change"],
        selector: select_system_info
    })

    const supports_clip_skip = system_info?.accepts_clip_skip !== false
    const schedulers = system_info?.schedulers ?? []

    return (
        <Section title="Sampling">
            <ParamSlider
                label="Steps"
                value={steps}
                min={1}
                max={50}
                step={1}
                on_change={(value) => generation_controller.set_params({ steps: value })}
            />
            <ParamSlider
                label="Guidance scale"
                value={guidance}
                min={0}
                max={15}
                step={0.5}
                on_change={(value) => generation_controller.set_params({ guidance: value })}
            />
            <ParamSlider
                label="Images"
                value={image_count}
                min={1}
                max={10}
                step={1}
                on_change={(value) => generation_controller.set_params({ image_count: value })}
            />
            {supports_clip_skip && (
                <ParamSlider
                    label="CLIP skip"
                    value={clip_skip}
                    min={0}
                    max={10}
                    step={1}
                    on_change={(value) => generation_controller.set_params({ clip_skip: value })}
                />
            )}
            {schedulers.length > 0 && (
                <div className="flex flex-col gap-1.5">
                    <Text variant="body">Scheduler</Text>
                    <Select
                        aria_label="Scheduler"
                        position="bottom-left"
                        className="w-full"
                        trigger_class_name="w-full min-w-0 h-10 px-3 text-sm"
                        value={schedulers.includes(scheduler) ? scheduler : schedulers[0]}
                        on_change={(next_scheduler) => generation_controller.set_params({ scheduler: next_scheduler })}
                        indicator={<ChevronDown width={14} height={14} className="text-ui-label-secondary" />}
                        selected_indicator={<Check width={14} height={14} />}
                        options={schedulers.map((name) => ({ value: name, label: name }))}
                    />
                </div>
            )}
            <div className="flex flex-col gap-1.5">
                <Text variant="body">Seed</Text>
                <div className="flex gap-2">
                    <TextField
                        type="number"
                        value={seed === null ? "" : String(seed)}
                        on_change={(next_value) =>
                            generation_controller.set_params({
                                seed: next_value ? Number(next_value) : null
                            })
                        }
                        placeholder="Random"
                        padded={false}
                        input_padding_class_name="px-3"
                        input_text_class_name="text-sm font-mono"
                        className="flex-1 h-10 bg-ui-fill-subtle"
                    />
                    <Button
                        variant="secondary"
                        size="sm"
                        motion="rubber"
                        click_effect={button_effects.bounce(1, 1.1)}
                        className="h-10 px-3.5 font-medium"
                        onClick={() =>
                            generation_controller.set_params({
                                seed: Math.floor(Math.random() * 2147483646) + 1
                            })
                        }
                    >
                        Pick
                    </Button>
                    <Button
                        variant="secondary"
                        size="sm"
                        motion="rubber"
                        className="h-10 px-3.5 font-medium"
                        onClick={() => generation_controller.set_params({ seed: null })}
                        disabled={seed === null}
                    >
                        Random
                    </Button>
                </div>
            </div>
        </Section>
    )
}

export function WorkspaceScreen() {
    return (
        <div className="w-full max-w-7xl mx-auto px-4 md:px-6 pt-3 pb-32">
            <div className="grid grid-cols-1 md:grid-cols-[minmax(340px,420px)_minmax(0,1fr)] gap-6 md:gap-8 items-start">
                <div className="min-w-0 md:order-last md:sticky md:top-[calc(0.75rem+var(--ui-safe-top))]">
                    <ResultPanel />
                </div>

                <div className="min-w-0 flex flex-col gap-6">
                    <WorkspaceInputsSection />
                    <WorkspacePromptSection />
                    <WorkspaceGenerateSection />
                    <StrengthSection />
                    <SizeSection />
                    <SamplingSection />
                </div>
            </div>
        </div>
    )
}
