"use client"

import { useCallback, useId } from "react"
import { join_classes } from "@/components/utils"

type StippleDot = {
    cx: number
    cy: number
    r: number
    opacity: number
}

type StippleClusterConfig = {
    count: number
    angle_start_deg: number
    angle_end_deg: number
    inner_radius: number
    outer_radius: number
    arch_boost: number
    dot_min: number
    dot_max: number
    opacity_min: number
    opacity_max: number
    radial_power: number
    seed: number
}

function create_seeded_random(seed: number) {
    let state = seed >>> 0
    return () => {
        state = (1664525 * state + 1013904223) >>> 0
        return state / 4294967296
    }
}

function generate_stipple_cluster(config: StippleClusterConfig): StippleDot[] {
    const rand = create_seeded_random(config.seed)
    const dots: StippleDot[] = []
    const angle_span = config.angle_end_deg - config.angle_start_deg

    for (let i = 0; i < config.count; i += 1) {
        // Slightly bias distribution toward the center of the angular arc
        const u_raw = rand()
        const u = 0.5 + (u_raw - 0.5) * (0.72 + 0.28 * rand())
        const angle_deg = config.angle_start_deg + angle_span * u
        const angle_rad = (angle_deg * Math.PI) / 180

        // Follow the organic butterfly-wing tip arch
        const arch = Math.sin(Math.PI * Math.min(1, Math.max(0, u)))
        const radial_t = Math.pow(rand(), config.radial_power)
        const base_min = config.inner_radius + config.arch_boost * arch * 0.45
        const base_max = config.outer_radius + config.arch_boost * arch
        const dist = base_min + (base_max - base_min) * radial_t

        const cx = 100 + Math.cos(angle_rad) * dist
        const cy = 100 + Math.sin(angle_rad) * dist

        // Finer, softer particles toward the outer fringe
        const falloff = Math.max(0.18, 1 - radial_t * 0.72)
        const r = config.dot_min + (config.dot_max - config.dot_min) * Math.pow(rand(), 1.35) * falloff
        const opacity =
            (config.opacity_min + (config.opacity_max - config.opacity_min) * rand()) * (0.35 + 0.65 * falloff)

        dots.push({
            cx: Math.round(cx * 10) / 10,
            cy: Math.round(cy * 10) / 10,
            r: Math.round(r * 100) / 100,
            opacity: Math.round(opacity * 100) / 100
        })
    }

    return dots
}

// Inner stipple band: dense, crisp diffusion grain tightly hugging each wing's dissolving edge
const INNER_STIPPLE_DOTS: StippleDot[] = [
    // Top-Left (NW): signature dense ink-grain dissolve along outer flank & tip
    ...generate_stipple_cluster({
        count: 115,
        angle_start_deg: 196,
        angle_end_deg: 254,
        inner_radius: 44,
        outer_radius: 72,
        arch_boost: 16,
        dot_min: 0.45,
        dot_max: 1.55,
        opacity_min: 0.55,
        opacity_max: 0.96,
        radial_power: 0.92,
        seed: 104729
    }),
    // Bottom-Left (SW): crisp dense dark grain along upper-left leading edge & tip
    ...generate_stipple_cluster({
        count: 72,
        angle_start_deg: 132,
        angle_end_deg: 168,
        inner_radius: 44,
        outer_radius: 72,
        arch_boost: 15,
        dot_min: 0.4,
        dot_max: 1.4,
        opacity_min: 0.48,
        opacity_max: 0.92,
        radial_power: 0.95,
        seed: 224737
    }),
    // Bottom-Right (SE): refined fine grain along lower-right trailing tip
    ...generate_stipple_cluster({
        count: 52,
        angle_start_deg: 28,
        angle_end_deg: 66,
        inner_radius: 56,
        outer_radius: 78,
        arch_boost: 14,
        dot_min: 0.4,
        dot_max: 1.25,
        opacity_min: 0.32,
        opacity_max: 0.78,
        radial_power: 1.0,
        seed: 350377
    }),
    // Top-Right (NE): delicate ethereal silver micro-speckles along upper arc
    ...generate_stipple_cluster({
        count: 38,
        angle_start_deg: 296,
        angle_end_deg: 336,
        inner_radius: 54,
        outer_radius: 78,
        arch_boost: 15,
        dot_min: 0.35,
        dot_max: 0.95,
        opacity_min: 0.14,
        opacity_max: 0.32,
        radial_power: 1.0,
        seed: 479909
    })
]

// Outer stipple band: fine dispersed diffusion dust coalescing inward into the wings
const OUTER_STIPPLE_DOTS: StippleDot[] = [
    // Top-Left (NW): outer feathered spray
    ...generate_stipple_cluster({
        count: 78,
        angle_start_deg: 198,
        angle_end_deg: 252,
        inner_radius: 62,
        outer_radius: 82,
        arch_boost: 14,
        dot_min: 0.35,
        dot_max: 1.15,
        opacity_min: 0.24,
        opacity_max: 0.78,
        radial_power: 0.85,
        seed: 611953
    }),
    // Bottom-Left (SW): soft fading mist across tip & lower-right flank
    ...generate_stipple_cluster({
        count: 54,
        angle_start_deg: 112,
        angle_end_deg: 162,
        inner_radius: 52,
        outer_radius: 78,
        arch_boost: 14,
        dot_min: 0.35,
        dot_max: 1.0,
        opacity_min: 0.1,
        opacity_max: 0.52,
        radial_power: 0.88,
        seed: 746773
    }),
    // Bottom-Right (SE): soft dust halo around tip
    ...generate_stipple_cluster({
        count: 36,
        angle_start_deg: 30,
        angle_end_deg: 64,
        inner_radius: 68,
        outer_radius: 84,
        arch_boost: 12,
        dot_min: 0.35,
        dot_max: 0.95,
        opacity_min: 0.16,
        opacity_max: 0.54,
        radial_power: 0.9,
        seed: 882377
    }),
    // Top-Right (NE): whisper-fine high-key dust
    ...generate_stipple_cluster({
        count: 24,
        angle_start_deg: 300,
        angle_end_deg: 334,
        inner_radius: 64,
        outer_radius: 84,
        arch_boost: 12,
        dot_min: 0.3,
        dot_max: 0.8,
        opacity_min: 0.08,
        opacity_max: 0.22,
        radial_power: 0.95,
        seed: 999983
    })
]

const LAUNCH_TOTAL_DURATION_MS = 1660

type LaunchLogoProps = {
    size?: number
    className?: string
}

/**
 * Pure GPU-composited SVG launch logo derived from the xFusion icon.
 *
 * Every animated layer is an independent <svg> element so WebKit (Tauri WKWebView)
 * and Chromium promote each layer to its own compositor texture (CALayer) and execute
 * all motion exclusively via hardware-accelerated `transform` and `opacity`.
 */
function LaunchLogo({ size = 160, className = "" }: LaunchLogoProps) {
    const uid = useId().replace(/:/g, "")

    return (
        <div
            className={join_classes("xfusion-launch-stage relative shrink-0", className)}
            style={{ width: size, height: size }}
            aria-hidden="true"
        >
            <style>{`
                .xfusion-launch-overlay {
                    will-change: opacity;
                    animation: xfusion_overlay_exit 0.26s cubic-bezier(0.4, 0, 0.2, 1) 1.40s forwards;
                }

                .xfusion-launch-stage {
                    transform-origin: 50% 50%;
                    will-change: transform;
                    backface-visibility: hidden;
                    animation: xfusion_stage_settle 1.25s cubic-bezier(0.16, 1, 0.3, 1) 0s both;
                }

                .xfusion-gpu-layer {
                    position: absolute;
                    inset: 0;
                    width: 100%;
                    height: 100%;
                    transform-origin: 50% 50%;
                    will-change: transform, opacity;
                    backface-visibility: hidden;
                    contain: layout style paint;
                }

                .xfusion-layer-ripple {
                    animation: xfusion_ripple_expand 0.82s cubic-bezier(0.16, 1, 0.3, 1) 0.02s both;
                }

                .xfusion-layer-nw {
                    animation: xfusion_wing_nw 0.84s cubic-bezier(0.16, 1, 0.3, 1) 0.06s both;
                }

                .xfusion-layer-se {
                    animation: xfusion_wing_se 0.84s cubic-bezier(0.16, 1, 0.3, 1) 0.12s both;
                }

                .xfusion-layer-ne {
                    animation: xfusion_wing_ne 0.88s cubic-bezier(0.16, 1, 0.3, 1) 0.18s both;
                }

                .xfusion-layer-sw {
                    animation: xfusion_wing_sw 0.88s cubic-bezier(0.16, 1, 0.3, 1) 0.22s both;
                }

                .xfusion-layer-ridges {
                    animation: xfusion_ridges_align 0.92s cubic-bezier(0.16, 1, 0.3, 1) 0.20s both;
                }

                .xfusion-layer-stipple-inner {
                    animation: xfusion_stipple_inner 0.88s cubic-bezier(0.16, 1, 0.3, 1) 0.26s both;
                }

                .xfusion-layer-stipple-outer {
                    animation: xfusion_stipple_outer 0.92s cubic-bezier(0.16, 1, 0.3, 1) 0.32s both;
                }

                .xfusion-layer-core {
                    animation: xfusion_core_ignite 0.72s cubic-bezier(0.16, 1, 0.3, 1) 0.00s both;
                }

                @keyframes xfusion_overlay_exit {
                    0% {
                        opacity: 1;
                    }
                    100% {
                        opacity: 0;
                    }
                }

                @keyframes xfusion_stage_settle {
                    0% {
                        transform: translate3d(0, 0, 0) rotate(-8deg) scale(0.92);
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                    }
                }

                @keyframes xfusion_ripple_expand {
                    0% {
                        transform: translate3d(0, 0, 0) scale(0.18);
                        opacity: 0;
                    }
                    28% {
                        opacity: 0.22;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) scale(1.06);
                        opacity: 0;
                    }
                }

                @keyframes xfusion_wing_nw {
                    0% {
                        transform: translate3d(-4px, -4px, 0) rotate(-14deg) scale(0.28);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_wing_se {
                    0% {
                        transform: translate3d(4px, 4px, 0) rotate(-14deg) scale(0.28);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_wing_ne {
                    0% {
                        transform: translate3d(5px, -5px, 0) rotate(14deg) scale(0.32);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_wing_sw {
                    0% {
                        transform: translate3d(-5px, 5px, 0) rotate(14deg) scale(0.32);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_ridges_align {
                    0% {
                        transform: translate3d(0, 0, 0) rotate(7deg) scale(0.42);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_stipple_inner {
                    0% {
                        transform: translate3d(0, 0, 0) rotate(-5deg) scale(1.13);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_stipple_outer {
                    0% {
                        transform: translate3d(0, 0, 0) rotate(8deg) scale(1.25);
                        opacity: 0;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                }

                @keyframes xfusion_core_ignite {
                    0% {
                        transform: translate3d(0, 0, 0) scale(0.2);
                        opacity: 0;
                    }
                    42% {
                        transform: translate3d(0, 0, 0) scale(1.15);
                        opacity: 1;
                    }
                    100% {
                        transform: translate3d(0, 0, 0) scale(1);
                        opacity: 1;
                    }
                }

                @media (prefers-reduced-motion: reduce) {
                    .xfusion-launch-stage,
                    .xfusion-layer-nw,
                    .xfusion-layer-se,
                    .xfusion-layer-ne,
                    .xfusion-layer-sw,
                    .xfusion-layer-ridges,
                    .xfusion-layer-stipple-inner,
                    .xfusion-layer-stipple-outer,
                    .xfusion-layer-core {
                        animation: xfusion_reduced_fade 0.4s ease-out both;
                    }
                    .xfusion-layer-ripple {
                        display: none;
                    }
                    @keyframes xfusion_reduced_fade {
                        0% {
                            opacity: 0;
                        }
                        100% {
                            opacity: 1;
                        }
                    }
                }
            `}</style>

            {/* Layer 1: Expanding hairline diffusion pulse */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-ripple">
                <circle cx="100" cy="100" r="68" stroke="currentColor" strokeWidth="0.85" strokeOpacity="0.55" />
                <circle
                    cx="100"
                    cy="100"
                    r="52"
                    stroke="currentColor"
                    strokeWidth="0.5"
                    strokeOpacity="0.32"
                    strokeDasharray="2 4"
                />
            </svg>

            {/* Layer 2: Top-Left Wing (NW) — Lush feathered ink silk folds */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-nw">
                <defs>
                    <linearGradient
                        id={`${uid}_nw_env`}
                        x1="100"
                        y1="100"
                        x2="32"
                        y2="34"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.72" />
                        <stop offset="52%" stopColor="currentColor" stopOpacity="0.48" />
                        <stop offset="82%" stopColor="currentColor" stopOpacity="0.16" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_nw_upper`}
                        x1="100"
                        y1="100"
                        x2="54"
                        y2="32"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.98" />
                        <stop offset="56%" stopColor="currentColor" stopOpacity="0.88" />
                        <stop offset="84%" stopColor="currentColor" stopOpacity="0.32" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_nw_mid`}
                        x1="100"
                        y1="100"
                        x2="36"
                        y2="42"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.96" />
                        <stop offset="54%" stopColor="currentColor" stopOpacity="0.9" />
                        <stop offset="82%" stopColor="currentColor" stopOpacity="0.42" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_nw_lower`}
                        x1="100"
                        y1="100"
                        x2="34"
                        y2="66"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.94" />
                        <stop offset="52%" stopColor="currentColor" stopOpacity="0.78" />
                        <stop offset="82%" stopColor="currentColor" stopOpacity="0.24" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                </defs>
                {/* Broad feathered base veil */}
                <path
                    d="M 100 100 C 101 72 80 39 50 30 C 35 28 28 40 34 57 C 44 80 69 98 100 100 Z"
                    fill={`url(#${uid}_nw_env)`}
                />
                {/* Upper steep curved ribbon */}
                <path
                    d="M 100 100 C 101 76 85 45 62 34 C 55 32 51 37 56 45 C 69 65 84 82 100 100 Z"
                    fill={`url(#${uid}_nw_upper)`}
                />
                {/* Primary central diagonal silk fold */}
                <path
                    d="M 100 100 C 89 79 67 52 44 38 C 36 35 34 43 40 53 C 56 75 78 90 100 100 Z"
                    fill={`url(#${uid}_nw_mid)`}
                />
                {/* Lower fanning silk fold */}
                <path
                    d="M 100 100 C 81 91 55 79 38 61 C 33 56 36 51 43 56 C 61 71 80 86 100 100 Z"
                    fill={`url(#${uid}_nw_lower)`}
                />
                {/* Sharp dark pinch under-accent */}
                <path d="M 100 100 C 82 96 63 90 50 79 C 61 95 81 101 100 100 Z" fill="currentColor" opacity="0.72" />
            </svg>

            {/* Layer 3: Bottom-Right Wing (SE) — Deep sweeping pleated charcoal folds */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-se">
                <defs>
                    <linearGradient
                        id={`${uid}_se_env`}
                        x1="100"
                        y1="100"
                        x2="168"
                        y2="168"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.68" />
                        <stop offset="56%" stopColor="currentColor" stopOpacity="0.44" />
                        <stop offset="86%" stopColor="currentColor" stopOpacity="0.14" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_se_upper`}
                        x1="100"
                        y1="100"
                        x2="168"
                        y2="132"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.92" />
                        <stop offset="54%" stopColor="currentColor" stopOpacity="0.74" />
                        <stop offset="86%" stopColor="currentColor" stopOpacity="0.18" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_se_mid`}
                        x1="100"
                        y1="100"
                        x2="164"
                        y2="162"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.94" />
                        <stop offset="58%" stopColor="currentColor" stopOpacity="0.86" />
                        <stop offset="88%" stopColor="currentColor" stopOpacity="0.34" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_se_lower`}
                        x1="100"
                        y1="100"
                        x2="146"
                        y2="172"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.90" />
                        <stop offset="60%" stopColor="currentColor" stopOpacity="0.76" />
                        <stop offset="88%" stopColor="currentColor" stopOpacity="0.26" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                </defs>
                {/* Broad soft charcoal base veil */}
                <path
                    d="M 100 100 C 130 100 158 119 170 148 C 174 162 162 173 147 169 C 121 161 102 133 100 100 Z"
                    fill={`url(#${uid}_se_env)`}
                />
                {/* Upper-right sweeping fold */}
                <path
                    d="M 100 100 C 124 101 149 112 164 132 C 169 138 164 143 155 138 C 137 123 119 111 100 100 Z"
                    fill={`url(#${uid}_se_upper)`}
                />
                {/* Primary central charcoal ribbon */}
                <path
                    d="M 100 100 C 119 111 144 131 164 152 C 169 158 162 166 153 160 C 134 142 117 122 100 100 Z"
                    fill={`url(#${uid}_se_mid)`}
                />
                {/* Lower deep sculpted fold */}
                <path
                    d="M 100 100 C 109 125 125 151 146 167 C 153 171 158 166 151 158 C 134 140 116 121 100 100 Z"
                    fill={`url(#${uid}_se_lower)`}
                />
            </svg>

            {/* Layer 4: Top-Right Wing (NE) — Ethereal luminous silver-gray silk ribbons */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-ne">
                <defs>
                    <linearGradient
                        id={`${uid}_ne_env`}
                        x1="100"
                        y1="100"
                        x2="174"
                        y2="30"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.10" />
                        <stop offset="46%" stopColor="currentColor" stopOpacity="0.15" />
                        <stop offset="82%" stopColor="currentColor" stopOpacity="0.11" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_ne_upper`}
                        x1="100"
                        y1="100"
                        x2="158"
                        y2="28"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.05" />
                        <stop offset="52%" stopColor="currentColor" stopOpacity="0.22" />
                        <stop offset="86%" stopColor="currentColor" stopOpacity="0.14" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_ne_lower`}
                        x1="100"
                        y1="100"
                        x2="172"
                        y2="60"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.30" />
                        <stop offset="48%" stopColor="currentColor" stopOpacity="0.20" />
                        <stop offset="86%" stopColor="currentColor" stopOpacity="0.08" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                </defs>
                {/* Airy wide silver silk veil */}
                <path
                    d="M 100 100 C 102 71 126 36 156 29 C 170 26 178 37 173 53 C 164 78 134 98 100 100 Z"
                    fill={`url(#${uid}_ne_env)`}
                />
                {/* Upper translucent arch */}
                <path
                    d="M 100 100 C 106 74 127 45 155 33 C 164 30 168 35 161 42 C 140 60 120 79 100 100 Z"
                    fill={`url(#${uid}_ne_upper)`}
                />
                {/* Mid luminous silk fold */}
                <path
                    d="M 100 100 C 119 81 144 60 168 45 C 174 42 175 49 167 56 C 147 73 123 88 100 100 Z"
                    fill={`url(#${uid}_ne_env)`}
                />
                {/* Lower soft shaded edge */}
                <path
                    d="M 100 100 C 123 94 149 80 168 61 C 171 57 167 54 160 60 C 142 76 122 89 100 100 Z"
                    fill={`url(#${uid}_ne_lower)`}
                />
            </svg>

            {/* Layer 5: Bottom-Left Wing (SW) — Signature split-tone (jet ink to silver mist) */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-sw">
                <defs>
                    <linearGradient
                        id={`${uid}_sw_dark`}
                        x1="100"
                        y1="100"
                        x2="28"
                        y2="152"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.96" />
                        <stop offset="56%" stopColor="currentColor" stopOpacity="0.88" />
                        <stop offset="86%" stopColor="currentColor" stopOpacity="0.38" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_sw_mid`}
                        x1="100"
                        y1="100"
                        x2="40"
                        y2="168"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.62" />
                        <stop offset="56%" stopColor="currentColor" stopOpacity="0.38" />
                        <stop offset="88%" stopColor="currentColor" stopOpacity="0.12" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_sw_mist`}
                        x1="100"
                        y1="100"
                        x2="64"
                        y2="170"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="currentColor" stopOpacity="0.22" />
                        <stop offset="58%" stopColor="currentColor" stopOpacity="0.10" />
                        <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
                    </linearGradient>
                </defs>
                {/* Ghostly lower-right misty veil */}
                <path
                    d="M 100 100 C 96 130 75 161 48 169 C 34 172 26 161 32 146 C 43 120 71 101 100 100 Z"
                    fill={`url(#${uid}_sw_mist)`}
                />
                {/* Sweeping jet-black upper-left crest */}
                <path
                    d="M 100 100 C 74 103 48 119 32 145 C 28 152 33 156 41 149 C 60 132 80 115 100 100 Z"
                    fill={`url(#${uid}_sw_dark)`}
                />
                {/* Diagonal mid-gray silk transition fold */}
                <path
                    d="M 100 100 C 81 117 59 139 39 158 C 34 163 39 167 48 160 C 68 142 84 122 100 100 Z"
                    fill={`url(#${uid}_sw_mid)`}
                />
                {/* Faint lower silk fold */}
                <path
                    d="M 100 100 C 90 125 75 151 54 166 C 49 170 54 171 61 165 C 79 149 92 126 100 100 Z"
                    fill={`url(#${uid}_sw_mist)`}
                />
            </svg>

            {/* Layer 6: Tapered luminous silk highlight veins (fade naturally at tips) */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-ridges">
                <defs>
                    <linearGradient id={`${uid}_v_nw`} x1="100" y1="100" x2="40" y2="44" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stopColor="var(--background)" stopOpacity="0.88" />
                        <stop offset="65%" stopColor="var(--background)" stopOpacity="0.52" />
                        <stop offset="100%" stopColor="var(--background)" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_v_se`}
                        x1="100"
                        y1="100"
                        x2="160"
                        y2="156"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="var(--background)" stopOpacity="0.85" />
                        <stop offset="65%" stopColor="var(--background)" stopOpacity="0.48" />
                        <stop offset="100%" stopColor="var(--background)" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_v_ne`}
                        x1="100"
                        y1="100"
                        x2="164"
                        y2="42"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="var(--background)" stopOpacity="0.92" />
                        <stop offset="70%" stopColor="var(--background)" stopOpacity="0.62" />
                        <stop offset="100%" stopColor="var(--background)" stopOpacity="0" />
                    </linearGradient>
                    <linearGradient
                        id={`${uid}_v_sw`}
                        x1="100"
                        y1="100"
                        x2="38"
                        y2="156"
                        gradientUnits="userSpaceOnUse"
                    >
                        <stop offset="0%" stopColor="var(--background)" stopOpacity="0.88" />
                        <stop offset="65%" stopColor="var(--background)" stopOpacity="0.52" />
                        <stop offset="100%" stopColor="var(--background)" stopOpacity="0" />
                    </linearGradient>
                </defs>
                {/* NW silk creases */}
                <path
                    d="M 100 100 C 85 81 65 59 44 44"
                    stroke={`url(#${uid}_v_nw)`}
                    strokeWidth="1.4"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 79 89 58 76 40 61"
                    stroke={`url(#${uid}_v_nw)`}
                    strokeWidth="1.05"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 93 78 79 54 61 38"
                    stroke={`url(#${uid}_v_nw)`}
                    strokeWidth="0.85"
                    strokeLinecap="round"
                />
                {/* SE silk creases */}
                <path
                    d="M 100 100 C 118 115 140 135 158 154"
                    stroke={`url(#${uid}_v_se)`}
                    strokeWidth="1.4"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 123 108 145 121 162 137"
                    stroke={`url(#${uid}_v_se)`}
                    strokeWidth="1.05"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 112 122 127 146 146 162"
                    stroke={`url(#${uid}_v_se)`}
                    strokeWidth="0.9"
                    strokeLinecap="round"
                />
                {/* NE silk creases */}
                <path
                    d="M 100 100 C 117 81 140 59 164 43"
                    stroke={`url(#${uid}_v_ne)`}
                    strokeWidth="1.55"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 109 77 129 52 154 36"
                    stroke={`url(#${uid}_v_ne)`}
                    strokeWidth="1.2"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 124 89 147 74 166 57"
                    stroke={`url(#${uid}_v_ne)`}
                    strokeWidth="1.0"
                    strokeLinecap="round"
                />
                {/* SW silk creases */}
                <path
                    d="M 100 100 C 80 116 59 136 40 155"
                    stroke={`url(#${uid}_v_sw)`}
                    strokeWidth="1.35"
                    strokeLinecap="round"
                />
                <path
                    d="M 100 100 C 74 108 53 123 36 140"
                    stroke={`url(#${uid}_v_sw)`}
                    strokeWidth="0.95"
                    strokeLinecap="round"
                />
            </svg>

            {/* Layer 7: Inner diffusion stipple band */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-stipple-inner">
                {INNER_STIPPLE_DOTS.map((dot, index) => (
                    <circle
                        key={index}
                        cx={dot.cx}
                        cy={dot.cy}
                        r={dot.r}
                        fill="currentColor"
                        fillOpacity={dot.opacity}
                    />
                ))}
            </svg>

            {/* Layer 8: Outer dispersed diffusion particles */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-stipple-outer">
                {OUTER_STIPPLE_DOTS.map((dot, index) => (
                    <circle
                        key={index}
                        cx={dot.cx}
                        cy={dot.cy}
                        r={dot.r}
                        fill="currentColor"
                        fillOpacity={dot.opacity}
                    />
                ))}
            </svg>

            {/* Layer 9: Center singularity pinpoint (luminous nexus where all 4 wings fuse) */}
            <svg viewBox="0 0 200 200" fill="none" className="xfusion-gpu-layer xfusion-layer-core">
                <defs>
                    <radialGradient id={`${uid}_core_pin`} cx="50%" cy="50%" r="50%">
                        <stop offset="0%" stopColor="var(--background)" stopOpacity="1" />
                        <stop offset="48%" stopColor="var(--background)" stopOpacity="0.9" />
                        <stop offset="100%" stopColor="var(--background)" stopOpacity="0" />
                    </radialGradient>
                </defs>
                <circle cx="100" cy="100" r="6.5" fill={`url(#${uid}_core_pin)`} />
            </svg>
        </div>
    )
}

export type LaunchAnimationProps = {
    className?: string
    on_finish?: () => void
}

function LaunchAnimation({ className, on_finish }: LaunchAnimationProps) {
    const attach_launch_timer = useCallback(
        (node: HTMLDivElement | null) => {
            if (!node) return
            const finish_timer = setTimeout(() => {
                on_finish?.()
            }, LAUNCH_TOTAL_DURATION_MS)

            return () => {
                clearTimeout(finish_timer)
            }
        },
        [on_finish]
    )

    return (
        <div
            ref={attach_launch_timer}
            className={join_classes(
                "xfusion-launch-overlay fixed inset-0 z-50 flex items-center justify-center bg-white dark:bg-black text-black dark:text-white overflow-hidden cursor-default",
                className
            )}
        >
            <LaunchLogo size={160} className="text-black dark:text-white" />
        </div>
    )
}

export { LaunchAnimation }
