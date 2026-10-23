# Image-to-video: primer fotograma y fotograma final

Resumen para no volver a leer Kling, Vidu y el motor en cada cambio. No copia interfaz, textos de ejemplo ni archivos de esos productos.

La función elegida es una sola toma: una imagen de inicio, un prompt, una duración, una resolución y, si hace falta, una imagen de cierre y una amplitud de movimiento. Quedan fuera elementos, multi-shot, voz, marca de agua, 4K y la cola en la nube.

## Cómo se miró

Kling y Vidu son servicios web. La vía útil es su documentación pública de API, no el binario ni el tráfico privado. El motor local es LTX-2.3 en MLX, ya presente en `engine/ltx-2-mlx`.

## Visto

- Kling 3.0 exige un primer fotograma y acepta un último fotograma opcional. El último fotograma solo, sin el primero, no sirve. Imágenes jpg, jpeg o png, máximo 50 MB, lado mínimo 300 px, aspecto entre 1:2.5 y 2.5:1. [Image to Video](https://kling.ai/document-api/api/video/3-0-omni/image-to-video.md)
- Kling 3.0: duración de 3 a 15 s, por defecto 5. Resolución `720p`, `1080p` o `4k`, por defecto `720p`. Audio `native` o `off`, por defecto `off`. El prompt llega a 3072 caracteres. [Image to Video](https://kling.ai/document-api/api/video/3-0-omni/image-to-video.md)
- Kling documenta 9:16 junto con 16:9 y 1:1 para video vertical. [Guía de image-to-video](https://kling.ai/quickstart/image-to-video-guide) y [modelos de video](https://kling.ai/blog/ai-video-generation-models)
- Vidu start-end toma dos imágenes: la primera es el inicio y la segunda es el cierre. El aspecto de cada una tiene que ser menor que 1:4 o 4:1. Pide que la resolución de una dividida por la otra quede entre 0.8 y 1.25. Formatos png, jpeg, jpg y webp, máximo 50 MB. [Start-End to Video](https://platform.vidu.com/docs/api-reference/video-models/vidu-q3/start-end-to-video)
- Vidu Q3 turbo, en ese mismo documento: duración de 1 a 16 s, por defecto 5. Resolución por defecto `720p`, con `540p`, `720p` y `1080p`. Audio encendido por defecto.
- Vidu image-to-video documenta `movement_amplitude` con `auto`, `small`, `medium` y `large`. [Image to Video](https://platform.vidu.com/docs/image-to-video.md). Las respuestas de ejemplo de start-end también devuelven `movement_amplitude: auto`.
- LTX-2.3 acepta `--image RUTA` en el fotograma 0 y otra vez con `last` para anclar el final. El ancho y el alto del video tienen que ser múltiplos de 64 en el pipeline de dos etapas. El modo `--distilled` no usa un parámetro de amplitud.

## Inferido

- La frase de movimiento (`small`, `medium`, `large`) es una aproximación local. LTX no tiene el control de Vidu, y la documentación no publica cómo Vidu traduce esa palabra a movimiento.
- “Resolución de inicio dividida por resolución de cierre” se lee aquí como cantidad de píxeles. El documento no dice si compara cada lado o el área.
- El movimiento de cámara, en la guía actual de Kling, va dentro del prompt. Un `camera_control` con valores numéricos aparece en un espejo de API de terceros, no en el esquema oficial de image-to-video 3.0 que se leyó. No se reconstruye ese objeto.

## Desconocido

- Si la interfaz actual de Kling sigue ofreciendo los presets viejos de cámara, además de describir la cámara en el prompt.
- Si el request de Vidu Q3 start-end todavía acepta `movement_amplitude`. El ejemplo de respuesta lo trae; el ejemplo de request leído no lo envía.
- Cuánto se aleja la calidad de LTX en esta Mac de un clip de Kling o Vidu en la nube. No se generó un par comparable.

## No cabe en esta Mac

4K, duraciones de 6 a 16 s, elementos con nombre, multi-shot, voz clonada, marca de agua y callbacks. El tope local es 10 s.

## Qué quedó reconstruido

Inicio obligatorio, cierre opcional, amplitud `auto | small | medium | large` escrita en el prompt, duración por defecto 5 s, preset 720 o 1080, semilla, audio encendido con `--no-audio` para apagarlo, y exportación a 1080×1920. Las imágenes se rechazan si no cumplen el tamaño, el peso o el aspecto vistos arriba.
