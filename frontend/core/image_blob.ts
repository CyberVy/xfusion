export function data_url_to_blob(data_url: string, fallback_mime = "image/png"): Blob {
    const comma_index = data_url.indexOf(",")
    let mime_type = fallback_mime
    let base64_payload = data_url

    if (data_url.startsWith("data:") && comma_index !== -1) {
        const header = data_url.slice(5, comma_index)
        const semi_index = header.indexOf(";")
        const parsed_mime = semi_index === -1 ? header : header.slice(0, semi_index)
        if (parsed_mime) mime_type = parsed_mime
        base64_payload = data_url.slice(comma_index + 1)
    }

    const binary = atob(base64_payload)
    const bytes = new Uint8Array(binary.length)
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i)
    }
    return new Blob([bytes], { type: mime_type })
}

export function blob_to_data_url(blob: Blob): Promise<string> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader()
        reader.onload = () => {
            if (typeof reader.result === "string") {
                resolve(reader.result)
            } else {
                reject(new Error("Failed to encode blob as data URL"))
            }
        }
        reader.onerror = () => reject(reader.error ?? new Error("Failed to read blob"))
        reader.readAsDataURL(blob)
    })
}

export function canvas_to_blob(canvas: HTMLCanvasElement, mime_type = "image/png"): Promise<Blob | null> {
    return new Promise((resolve) => {
        canvas.toBlob((blob) => resolve(blob), mime_type)
    })
}
