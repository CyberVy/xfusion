import { createRoot } from "react-dom/client"
import { App } from "@/blocks"
import { settings_controller } from "@/core/controllers/settings_controller"
import { mount_debug_controllers } from "@/core/controllers/mount"
import { consola } from "consola"
import { is_in_native } from "@/infra/device"
import { register_runtime_inject_script } from "@/infra/runtime_inject"
import { service_worker_api_call } from "@/infra/service_worker"

const logger = consola.withTag("App")

function warm_static_cache(): void {
    void service_worker_api_call<void>({ type: "static_cache_update" }).catch((err) => {
        logger.warn("Failed to warm static resource cache", err)
    })
}

async function init_runtime_inject(): Promise<void> {
    if (!is_in_native()) return
    try {
        const { default: script } = await import("virtual:inject")
        await register_runtime_inject_script(script)
    } catch (err) {
        console.warn("Failed to load runtime inject bundle", err)
    }
}

function apply_url_params(): void {
    // Handle URL parameter for API configuration (e.g., https://app.domain/?api=http://gpu.server:8000)
    try {
        const url = new URL(location.href)
        const query_api = url.searchParams.get("api")
        if (query_api) {
            settings_controller.set("api_url", query_api)
            history.replaceState(null, "", "/")
        }
    } catch {
        // Ignore SSR/URL parsing issues
    }
}

function mount() {
    void init_runtime_inject().finally(() => {
        mount_debug_controllers()
        apply_url_params()
        const root_element = document.getElementById("root")
        if (root_element) {
            createRoot(root_element).render(<App />)
        }
    })
}

function bootstrap() {
    const native_entry_url = import.meta.env.VITE_NATIVE_ENTRY_URL
    if (!import.meta.env.DEV && is_in_native() && native_entry_url) {
        try {
            if (window.location.origin !== new URL(native_entry_url).origin) {
                location.replace(native_entry_url)
                return
            }
        } catch {
            // Invalid URL, continue normal bootstrap
        }
    }

    if (navigator.serviceWorker && ["https:", "http:"].includes(location.protocol)) {
        const is_first_launch = !navigator.serviceWorker.controller

        navigator.serviceWorker
            .register("/sw.js")
            .then(() => {
                console.log("Service worker is registered successfully.")
            })
            .catch((err) => {
                console.error("Failed to register Service worker.", err)
            })

        navigator.serviceWorker.ready.then(() => {
            mount()
            if (!is_first_launch) return
            if (navigator.serviceWorker.controller) {
                warm_static_cache()
            } else {
                navigator.serviceWorker.addEventListener("controllerchange", warm_static_cache, { once: true })
            }
        })
    } else {
        mount()
    }
}

bootstrap()
