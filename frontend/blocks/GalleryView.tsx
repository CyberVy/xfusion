"use client"

import { X, Images, Download, Trash2, WandSparkles, Copy, Eye } from "lucide-react"
import { useState, useCallback } from "react"
import {
    Badge,
    Button,
    Card,
    ContextMenu,
    EmptyState,
    Image,
    Modal,
    Text,
    VirtualGrid,
    view_switcher_controller
} from "@/components"
import { generation_controller } from "@/core/controllers"
import { useController } from "@/components/hooks"
import type { GeneratedImageItem } from "@/core/api"
import type { GenerationState } from "@/core/controllers"

const select_history = (s: GenerationState) => s.history

function copy_prompt_to_clipboard(prompt: string) {
    if (!prompt) return
    navigator.clipboard?.writeText(prompt)
}

function download_artwork(item: GeneratedImageItem) {
    const link = document.createElement("a")
    link.href = item.image_url
    link.download = `xfusion_${item.seed}.png`
    link.click()
}

type GalleryArtworkCardProps = {
    item: GeneratedImageItem
    on_inspect: (item: GeneratedImageItem) => void
    on_reuse_prompt: (item: GeneratedImageItem) => void
    on_delete: (id: string, e?: React.MouseEvent) => void
}

function GalleryArtworkCard({ item, on_inspect, on_reuse_prompt, on_delete }: GalleryArtworkCardProps) {
    return (
        <ContextMenu
            sections={[
                {
                    items: [
                        {
                            key: "inspect",
                            label: "View details",
                            icon: <Eye width={16} height={16} />,
                            native_icon: "eye",
                            on_click: () => on_inspect(item)
                        },
                        {
                            key: "reuse",
                            label: "Reuse parameters",
                            icon: <WandSparkles width={16} height={16} />,
                            native_icon: "wand.and.stars",
                            on_click: () => on_reuse_prompt(item)
                        },
                        {
                            key: "copy_prompt",
                            label: "Copy prompt",
                            icon: <Copy width={16} height={16} />,
                            native_icon: "doc.on.doc",
                            disabled: !item.prompt,
                            on_click: () => copy_prompt_to_clipboard(item.prompt)
                        },
                        {
                            key: "download",
                            label: "Download",
                            icon: <Download width={16} height={16} />,
                            native_icon: "arrow.down.to.line",
                            on_click: () => download_artwork(item)
                        },
                        {
                            key: "delete",
                            label: "Delete artwork",
                            icon: <Trash2 width={16} height={16} />,
                            native_icon: "trash",
                            tone: "destructive",
                            on_click: () => on_delete(item.id)
                        }
                    ]
                }
            ]}
            on_click_trigger={() => on_inspect(item)}
            className="h-full"
            close_label="Close"
        >
            <Card
                aspect="square"
                className="cursor-pointer hover:-translate-y-1"
                media={
                    <Image
                        src={item.image_url}
                        alt={item.prompt}
                        className="w-full h-full object-cover group-hover:scale-105 transition duration-300"
                        loading="lazy"
                    />
                }
                hover_icon={<Eye width={20} height={20} />}
                top_left={
                    <Badge mono className="uppercase">
                        {item.type}
                    </Badge>
                }
                top_right={
                    <Button
                        variant="unstyled"
                        size="icon"
                        shape="pill"
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={(e) => on_delete(item.id, e)}
                        className="size-7 bg-ui-scrim text-ui-label-overlay opacity-0 group-hover:opacity-100 focus-visible:opacity-100 hover:bg-ui-scrim-strong"
                        title="Delete"
                        aria-label="Delete artwork"
                    >
                        <Trash2 width={13} height={13} />
                    </Button>
                }
                title={item.prompt || "(no prompt)"}
                title_lines={2}
                meta={`${item.width}×${item.height}`}
                meta_trailing={item.elapsed_seconds !== undefined ? `${item.elapsed_seconds}s` : undefined}
            />
        </ContextMenu>
    )
}

export function GalleryView() {
    const history = useController(generation_controller, {
        events: ["history_change"],
        selector: select_history
    })

    const [inspected_item, set_inspected_item] = useState<GeneratedImageItem | null>(null)
    const [cached_item, set_cached_item] = useState<GeneratedImageItem | null>(null)

    const open_inspection = useCallback((item: GeneratedImageItem) => {
        view_switcher_controller.hide_toolbar()
        set_inspected_item(item)
        set_cached_item(item)
    }, [])

    const close_inspection = useCallback(() => {
        view_switcher_controller.show_toolbar()
        set_inspected_item(null)
    }, [])

    const current_modal_item = inspected_item ?? cached_item

    const handle_delete = useCallback(async (id: string, e?: React.MouseEvent) => {
        e?.stopPropagation()
        await generation_controller.delete_image(id)
        set_inspected_item((prev) => {
            if (prev?.id === id) {
                view_switcher_controller.show_toolbar()
                return null
            }
            return prev
        })
    }, [])

    const handle_reuse_prompt = useCallback(
        (item: GeneratedImageItem) => {
            generation_controller.reuse_settings(item)
            generation_controller.select_image(item)
            close_inspection()
            view_switcher_controller.switch_view("create", "xfusion_switcher")
        },
        [close_inspection]
    )

    return (
        <div className="w-full max-w-6xl mx-auto px-4 py-6 pb-28">
            <div className="flex items-center justify-between mb-6">
                <div>
                    <Text as="h2" variant="title" weight="semibold">
                        Artworks Gallery
                    </Text>
                    <Text as="p" variant="caption" tone="secondary">
                        {history.length} creations saved in local device storage
                    </Text>
                </div>
            </div>

            {history.length === 0 ? (
                <EmptyState
                    size="page"
                    icon={<Images width={48} height={48} />}
                    title="No artworks generated yet"
                    description="Images you generate are saved on this device and listed here."
                />
            ) : (
                <VirtualGrid
                    items={history}
                    get_item_key={(item) => item.id}
                    grid_class_name="grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-4"
                    estimate_row_height={260}
                    render_item={(item) => (
                        <GalleryArtworkCard
                            item={item}
                            on_inspect={open_inspection}
                            on_reuse_prompt={handle_reuse_prompt}
                            on_delete={handle_delete}
                        />
                    )}
                />
            )}

            {/* Artwork Details Modal */}
            <Modal
                open={!!inspected_item}
                on_close={close_inspection}
                duration={200}
                container_class_name="p-4 sm:p-6"
                className="p-5 sm:p-6 max-w-3xl w-full max-h-[88vh] overflow-y-auto"
            >
                {current_modal_item && (
                    <div className="flex flex-col md:flex-row gap-6">
                        <div className="md:w-1/2 flex items-center justify-center bg-ui-fill-subtle rounded-2xl overflow-hidden aspect-square p-2.5 sm:p-3">
                            <Image
                                src={current_modal_item.image_url}
                                alt={current_modal_item.prompt}
                                className="max-w-full max-h-full object-contain rounded-xl"
                            />
                        </div>

                        <div className="md:w-1/2 flex flex-col justify-between">
                            <div className="flex flex-col gap-3.5">
                                <div className="flex justify-between items-start">
                                    <Badge tone="subtle" mono className="px-2.5 py-1 uppercase">
                                        {current_modal_item.type}
                                    </Badge>
                                    <Button
                                        variant="outline"
                                        size="icon"
                                        shape="pill"
                                        className="size-7"
                                        onClick={close_inspection}
                                        aria-label="Close"
                                    >
                                        <X width={14} height={14} />
                                    </Button>
                                </div>

                                <div>
                                    <Text
                                        as="h4"
                                        variant="footnote"
                                        weight="semibold"
                                        tone="secondary"
                                        className="uppercase tracking-wider"
                                    >
                                        Prompt
                                    </Text>
                                    <Text
                                        as="p"
                                        variant="caption"
                                        className="mt-1.5 p-3 rounded-xl bg-ui-fill-subtle max-h-24 overflow-y-auto leading-relaxed"
                                    >
                                        {current_modal_item.prompt || "(no prompt)"}
                                    </Text>
                                </div>

                                {current_modal_item.negative_prompt && (
                                    <div>
                                        <Text
                                            as="h4"
                                            variant="footnote"
                                            weight="semibold"
                                            tone="secondary"
                                            className="uppercase tracking-wider"
                                        >
                                            Negative Prompt
                                        </Text>
                                        <Text
                                            as="p"
                                            variant="footnote"
                                            tone="secondary"
                                            className="mt-1.5 p-2.5 rounded-xl bg-ui-fill-subtle max-h-16 overflow-y-auto leading-relaxed"
                                        >
                                            {current_modal_item.negative_prompt}
                                        </Text>
                                    </div>
                                )}

                                <div className="grid grid-cols-2 gap-2 p-3.5 rounded-xl bg-ui-fill-subtle">
                                    <Text as="div" variant="footnote" mono>
                                        Seed: {current_modal_item.seed}
                                    </Text>
                                    <Text as="div" variant="footnote" mono>
                                        Size: {current_modal_item.width}×{current_modal_item.height}
                                    </Text>
                                    {current_modal_item.elapsed_seconds !== undefined && (
                                        <Text as="div" variant="footnote" mono>
                                            Time: {current_modal_item.elapsed_seconds}s
                                        </Text>
                                    )}
                                </div>
                            </div>

                            <div className="flex gap-2.5 mt-6">
                                <Button
                                    variant="outline"
                                    size="auto"
                                    className="flex-1 py-2.5 px-4"
                                    onClick={() => handle_reuse_prompt(current_modal_item)}
                                >
                                    <span className="inline-flex items-center gap-1.5">
                                        <WandSparkles width={14} height={14} />
                                        <Text variant="caption" weight="semibold" tone="inherit">
                                            Reuse Prompt
                                        </Text>
                                    </span>
                                </Button>
                                <a
                                    href={current_modal_item.image_url}
                                    download={`xfusion_${current_modal_item.seed}.png`}
                                    className="flex-1 py-2.5 rounded-xl bg-ui-fill-solid text-ui-label-inverse flex items-center justify-center hover:opacity-90 transition"
                                >
                                    <Download width={14} height={14} className="mr-1.5" />
                                    <Text variant="caption" weight="semibold" tone="inherit">
                                        Download
                                    </Text>
                                </a>
                            </div>
                        </div>
                    </div>
                )}
            </Modal>
        </div>
    )
}
