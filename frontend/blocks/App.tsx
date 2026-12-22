"use client"

import "./globals.css"
import { WandSparkles, Box, Images, Settings } from "lucide-react"
import { useState } from "react"
import { ViewSwitcher } from "@/components"
import { WorkspaceView } from "./WorkspaceView"
import { ModelManageView } from "./ModelManageView"
import { GalleryView } from "./GalleryView"
import { SettingsView } from "./SettingsView"
import { LaunchAnimation } from "./LaunchAnimation"

type ActiveView = "create" | "models" | "gallery" | "settings"

export function App() {
    const [show_launch_animation, set_show_launch_animation] = useState(true)
    const [active_view, set_active_view] = useState<ActiveView>("create")

    return (
        <>
            <div className="min-h-screen" {...(show_launch_animation ? { inert: true } : {})}>
                <ViewSwitcher<ActiveView>
                    id="xfusion_switcher"
                    toolbar_layout="bottom-floating"
                    toolbar_hidden={show_launch_animation}
                    active_view_id={active_view}
                    on_view_change={set_active_view}
                    keep_alive_default={true}
                    views={[
                        {
                            id: "create",
                            icon: <WandSparkles width={22} height={22} />,
                            native_icon: "wand.and.stars",
                            label: "Create",
                            swipe_enabled: false,
                            content: <WorkspaceView />
                        },
                        {
                            id: "models",
                            icon: <Box width={22} height={22} />,
                            native_icon: "cube",
                            label: "Models",
                            swipe_enabled: false,
                            content: <ModelManageView />
                        },
                        {
                            id: "gallery",
                            icon: <Images width={22} height={22} />,
                            native_icon: "photo.on.rectangle.angled",
                            label: "Gallery",
                            swipe_enabled: false,
                            content: <GalleryView />
                        },
                        {
                            id: "settings",
                            icon: <Settings width={22} height={22} />,
                            native_icon: "gearshape",
                            label: "Settings",
                            swipe_enabled: false,
                            content: <SettingsView />
                        }
                    ]}
                />
            </div>

            {show_launch_animation && <LaunchAnimation on_finish={() => set_show_launch_animation(false)} />}
        </>
    )
}
