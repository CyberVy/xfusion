"use client"

import { useRef, useState } from "react"
import type { PointerEvent } from "react"
import { Button, Text } from "@/components"
import { canvas_to_blob } from "@/core/image_blob"

export type MaskPainterProps = {
    image_url: string
    on_mask_change: (mask: Blob | null) => void
}

type CanvasPoint = { x: number; y: number }

export function MaskPainter({ image_url, on_mask_change }: MaskPainterProps) {
    const canvas_ref = useRef<HTMLCanvasElement | null>(null)
    const last_point_ref = useRef<CanvasPoint | null>(null)
    const mask_version_ref = useRef(0)
    const [natural_size, set_natural_size] = useState<{ width: number; height: number } | null>(null)
    const [brush_size, set_brush_size] = useState(36)

    const to_canvas_point = (e: PointerEvent<HTMLCanvasElement>): CanvasPoint => {
        const rect = e.currentTarget.getBoundingClientRect()
        const scale = e.currentTarget.width / rect.width
        return { x: (e.clientX - rect.left) * scale, y: (e.clientY - rect.top) * scale }
    }

    const draw_segment = (canvas: HTMLCanvasElement, from: CanvasPoint, to: CanvasPoint) => {
        const ctx = canvas.getContext("2d")
        if (!ctx) return
        ctx.lineWidth = brush_size * (canvas.width / canvas.getBoundingClientRect().width)
        ctx.lineCap = "round"
        ctx.lineJoin = "round"
        // oxlint-disable-next-line local/no-raw-colors -- mask pixel data, not a UI color
        ctx.strokeStyle = "#ffffff"
        ctx.beginPath()
        ctx.moveTo(from.x, from.y)
        ctx.lineTo(to.x, to.y)
        ctx.stroke()
    }

    const handle_pointer_down = (e: PointerEvent<HTMLCanvasElement>) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        const point = to_canvas_point(e)
        draw_segment(e.currentTarget, point, point)
        last_point_ref.current = point
    }

    const handle_pointer_move = (e: PointerEvent<HTMLCanvasElement>) => {
        if (!last_point_ref.current) return
        const point = to_canvas_point(e)
        draw_segment(e.currentTarget, last_point_ref.current, point)
        last_point_ref.current = point
    }

    const handle_pointer_end = async (e: PointerEvent<HTMLCanvasElement>) => {
        if (!last_point_ref.current) return
        last_point_ref.current = null
        const version = ++mask_version_ref.current
        const blob = await canvas_to_blob(e.currentTarget, "image/png")
        if (version !== mask_version_ref.current) return
        on_mask_change(blob)
    }

    const clear_mask = () => {
        mask_version_ref.current++
        const canvas = canvas_ref.current
        canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height)
        on_mask_change(null)
    }

    return (
        <div className="flex flex-col items-center gap-3 w-full">
            <div className="relative max-w-full">
                <img
                    src={image_url}
                    alt="Inpainting source"
                    onLoad={(e) =>
                        set_natural_size({
                            width: e.currentTarget.naturalWidth,
                            height: e.currentTarget.naturalHeight
                        })
                    }
                    className="block max-w-full max-h-[50vh] w-auto h-auto rounded-xl pointer-events-none"
                    draggable={false}
                />
                {natural_size && (
                    <canvas
                        ref={canvas_ref}
                        width={natural_size.width}
                        height={natural_size.height}
                        onPointerDown={handle_pointer_down}
                        onPointerMove={handle_pointer_move}
                        onPointerUp={handle_pointer_end}
                        onPointerCancel={handle_pointer_end}
                        className="absolute inset-0 w-full h-full rounded-xl cursor-crosshair touch-none mix-blend-difference"
                    />
                )}
            </div>

            <div className="flex items-center gap-3 w-full text-ui-label-secondary px-3 py-2 rounded-xl bg-ui-fill-subtle">
                <Text variant="caption" weight="medium" tone="inherit" className="shrink-0">
                    Brush
                </Text>
                <input
                    type="range"
                    min={8}
                    max={120}
                    value={brush_size}
                    onChange={(e) => set_brush_size(Number(e.target.value))}
                    className="flex-1 accent-ui-fill-solid cursor-pointer"
                />
                <Text variant="caption" tone="inherit" mono align="right" className="w-8">
                    {brush_size}
                </Text>
                <Button
                    variant="secondary"
                    size="xs"
                    shape="rounded"
                    motion="rubber"
                    className="h-7"
                    onClick={clear_mask}
                >
                    Clear mask
                </Button>
            </div>
        </div>
    )
}
