"use client"

import { Download, RefreshCw, WandSparkles, Copy, Trash2, Image } from "lucide-react"
import { Button, ContextMenu, EmptyState, HorizontalScroller, Image as ImageView, Text } from "@/components"
import { useController } from "@/components/hooks"
import { generation_controller } from "@/core/controllers"
import type { GeneratedImageItem } from "@/core/api"
import type { GenerationState } from "@/core/controllers"

const RECENT_RESULT_COUNT = 24

const select_selected_image = (s: GenerationState) => s.selected_image
const select_selected_image_id = (s: GenerationState) => s.selected_image?.id ?? null
const select_history = (s: GenerationState) => s.history
const select_status = (s: GenerationState) => s.status
const select_is_generating = (s: GenerationState) => s.status.is_generating

async function copy_image_to_clipboard(image_url: string) {
    try {
        const res = await fetch(image_url)
        const blob = await res.blob()
        await navigator.clipboard?.write?.([
            new ClipboardItem({
                [blob.type || "image/png"]: blob
            })
        ])
    } catch {
        // Ignore clipboard write failures
    }
}

function download_image_file(item: GeneratedImageItem) {
    const link = document.createElement("a")
    link.href = item.image_url
    link.download = `xfusion_${item.type}_${item.seed}.png`
    link.click()
}

function GenerationProgressOverlay() {
    const status = useController(generation_controller, {
        events: ["status_change"],
        selector: select_status
    })

    if (!status.is_generating) return null

    return (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-ui-label-secondary bg-ui-surface-glass backdrop-blur-xs">
            <RefreshCw width={28} height={28} className="animate-spin" />
            <Text variant="body" tone="inherit" align="center" className="px-6">
                {status.progress?.active
                    ? `Step ${status.progress.step} / ${status.progress.total_steps} · image ${status.progress.image_index + 1} / ${status.progress.image_count}`
                    : "Generating..."}
            </Text>
            <Button
                variant="ghost"
                size="xs"
                shape="pill"
                onClick={() => generation_controller.cancel_generation()}
                className="underline mt-0.5"
            >
                Cancel
            </Button>
        </div>
    )
}

function SelectedResultStage() {
    const selected = useController(generation_controller, {
        events: ["selection_change"],
        selector: select_selected_image
    })
    const is_generating = useController(generation_controller, {
        events: ["status_change"],
        selector: select_is_generating
    })

    return (
        <>
            <div className="relative flex items-center justify-center min-h-[40vh] md:min-h-[60vh] rounded-3xl bg-ui-fill-subtle p-3 sm:p-4 overflow-hidden">
                {selected ? (
                    <ContextMenu
                        className="w-full h-full flex items-center justify-center"
                        sections={[
                            {
                                items: [
                                    {
                                        key: "reuse",
                                        label: "Reuse parameters",
                                        icon: <WandSparkles width={16} height={16} />,
                                        native_icon: "wand.and.stars",
                                        on_click: () => generation_controller.reuse_settings(selected)
                                    },
                                    {
                                        key: "copy_prompt",
                                        label: "Copy prompt",
                                        icon: <Copy width={16} height={16} />,
                                        native_icon: "doc.on.doc",
                                        disabled: !selected.prompt,
                                        on_click: () => {
                                            if (selected.prompt) {
                                                navigator.clipboard?.writeText(selected.prompt)
                                            }
                                        }
                                    },
                                    {
                                        key: "copy_image",
                                        label: "Copy image",
                                        icon: <Image width={16} height={16} />,
                                        native_icon: "photo",
                                        on_click: () => copy_image_to_clipboard(selected.image_url)
                                    },
                                    {
                                        key: "download",
                                        label: "Download",
                                        icon: <Download width={16} height={16} />,
                                        native_icon: "arrow.down.to.line",
                                        on_click: () => download_image_file(selected)
                                    },
                                    {
                                        key: "delete",
                                        label: "Delete from history",
                                        icon: <Trash2 width={16} height={16} />,
                                        native_icon: "trash",
                                        tone: "destructive",
                                        on_click: () => generation_controller.delete_image(selected.id)
                                    }
                                ]
                            }
                        ]}
                        close_label="Close"
                    >
                        <ImageView
                            src={selected.image_url}
                            alt={selected.prompt}
                            className={`max-w-full max-h-[65vh] object-contain rounded-2xl transition-opacity ${
                                is_generating ? "opacity-30" : ""
                            }`}
                        />
                    </ContextMenu>
                ) : (
                    !is_generating && (
                        <EmptyState
                            icon={<WandSparkles width={36} height={36} />}
                            title="Results will appear here"
                            className="py-8!"
                        />
                    )
                )}

                <GenerationProgressOverlay />
            </div>

            {selected && (
                <div className="flex items-start justify-between gap-4 px-2 py-0.5">
                    <div className="min-w-0 flex flex-col gap-1">
                        <Text as="p" variant="body" lines={2} className="leading-relaxed">
                            {selected.prompt || "(no prompt)"}
                        </Text>
                        <Text as="p" variant="caption" tone="secondary" mono>
                            {selected.type} · {selected.width}×{selected.height} · seed {selected.seed}
                            {selected.elapsed_seconds !== undefined && ` · ${selected.elapsed_seconds}s`}
                        </Text>
                    </div>
                    <div className="flex shrink-0 gap-2 items-center pt-0.5">
                        <Button
                            variant="secondary"
                            size="sm"
                            shape="pill"
                            className="h-9 px-3.5 font-medium"
                            onClick={() => generation_controller.reuse_settings(selected)}
                            title="Copy prompt, seed and size into the editor"
                        >
                            Reuse
                        </Button>
                        <a
                            href={selected.image_url}
                            download={`xfusion_${selected.type}_${selected.seed}.png`}
                            className="size-9 rounded-full flex items-center justify-center bg-ui-fill-solid text-ui-label-inverse hover:opacity-85 transition"
                            title="Download"
                        >
                            <Download width={16} height={16} />
                        </a>
                    </div>
                </div>
            )}
        </>
    )
}

function RecentResultsStrip() {
    const history = useController(generation_controller, {
        events: ["history_change"],
        selector: select_history
    })
    const selected_id = useController(generation_controller, {
        events: ["selection_change"],
        selector: select_selected_image_id
    })

    const recent_items = history.slice(0, RECENT_RESULT_COUNT)
    if (recent_items.length <= 1) return null

    return (
        <HorizontalScroller className="gap-2.5 py-2 px-1.5">
            {recent_items.map((item) => (
                <ContextMenu
                    key={item.id}
                    sections={[
                        {
                            items: [
                                {
                                    key: "select",
                                    label: "Select image",
                                    icon: <Image width={16} height={16} />,
                                    native_icon: "photo",
                                    on_click: () => generation_controller.select_image(item)
                                },
                                {
                                    key: "reuse",
                                    label: "Reuse parameters",
                                    icon: <WandSparkles width={16} height={16} />,
                                    native_icon: "wand.and.stars",
                                    on_click: () => generation_controller.reuse_settings(item)
                                },
                                {
                                    key: "copy_prompt",
                                    label: "Copy prompt",
                                    icon: <Copy width={16} height={16} />,
                                    native_icon: "doc.on.doc",
                                    disabled: !item.prompt,
                                    on_click: () => {
                                        if (item.prompt) {
                                            navigator.clipboard?.writeText(item.prompt)
                                        }
                                    }
                                },
                                {
                                    key: "download",
                                    label: "Download",
                                    icon: <Download width={16} height={16} />,
                                    native_icon: "arrow.down.to.line",
                                    on_click: () => download_image_file(item)
                                },
                                {
                                    key: "delete",
                                    label: "Delete",
                                    icon: <Trash2 width={16} height={16} />,
                                    native_icon: "trash",
                                    tone: "destructive",
                                    on_click: () => generation_controller.delete_image(item.id)
                                }
                            ]
                        }
                    ]}
                    on_click_trigger={() => generation_controller.select_image(item)}
                    className={`shrink-0 size-16 rounded-xl overflow-hidden cursor-pointer transition ${
                        item.id === selected_id ? "ring-2 ring-ui-fill-solid" : "opacity-60 hover:opacity-100"
                    }`}
                    close_label="Close"
                >
                    <ImageView
                        src={item.image_url}
                        alt={item.prompt}
                        className="w-full h-full object-cover"
                        loading="lazy"
                    />
                </ContextMenu>
            ))}
        </HorizontalScroller>
    )
}

export function ResultPanel() {
    return (
        <div className="flex flex-col gap-3.5">
            <SelectedResultStage />
            <RecentResultsStrip />
        </div>
    )
}
