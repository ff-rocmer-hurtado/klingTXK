# KlingTrix

Anima una imagen en esta Mac (M1 Max) y deja el video en vertical para Instagram.

El motor es [LTX-2.3](https://github.com/dgrauet/ltx-2-mlx) en MLX, modo destilado. Genera a una resolución que el modelo acepta y FFmpeg recorta el resultado a **1080×1920**.

| Preset | El modelo genera | El archivo final |
| --- | --- | --- |
| `720` (default) | 704×1280 | 1080×1920 |
| `1080` | 1088×1920 | 1080×1920 |

La duración se ajusta a la rejilla del modelo, a 24 fps. El valor por defecto es 5 s (121 fotogramas), el mismo punto de partida que Kling 3.0 y Vidu Q3. En esta Mac el tope es 10 s (241 fotogramas). A partir de 6 s el modelo se carga por bloques.

También acepta una imagen de cierre y una amplitud de movimiento (`auto`, `small`, `medium`, `large`). El detalle de qué se tomó de cada producto, y qué quedó como aproximación, está en `research/image-to-video.md`.

## Preparar

```bash
cd ~/Documents/KlingTrix
uv sync --python /opt/homebrew/bin/python3.12
uv run klingtrix setup
```

`setup` instala el motor en `engine/ltx-2-mlx`. `uv run klingtrix download` baja solo los archivos del modo destilado a `models/` (unos 30 GB) y el codificador de texto Gemma a `.cache/` (unos 8 GB). El repositorio completo del modelo pesa 87.5 GB y no hace falta. Si no se corre antes, la primera generación hace esa descarga.

En el M1 Max, un clip de 2 segundos a 704×1280 tarda unos 6 minutos.

## Prompts

Escribe el prompt en inglés: el modelo se entrenó con descripciones en inglés. Lo que mejor funcionó en las pruebas:

- Empieza por lo que tiene que moverse y descríbelo con fuerza (“wings flap strongly and rhythmically”).
- Di qué se queda quieto (“she stays seated in the same pose, her body and legs do not move”). Sin eso, el modelo mueve manos o cuerpo y salen manchas.
- Termina con “Static camera, no zoom, no cuts.”
- Usa `--motion medium` cuando el movimiento de fondo (alas, pelo, tela) se queda corto con `small`.

## Interfaz

```bash
cd ~/Documents/KlingTrix
uv run klingtrix ui
```

Se abre en el navegador. Elige la imagen, escribe el movimiento y pulsa **Generar**. El estado pasa a **Listo** y muestra la ruta del MP4. El archivo queda en `output/`.

## Generar desde la terminal

```bash
uv run klingtrix generate foto.jpg \
  --prompt "la cámara se acerca despacio y el pelo se mueve con el viento" \
  --motion small \
  --seconds 5
```

Con imagen de cierre:

```bash
uv run klingtrix generate inicio.jpg \
  --end cierre.jpg \
  --prompt "la persona se da vuelta hacia la ventana" \
  --motion medium
```

El MP4 de Instagram queda en `output/foto.mp4`. El clip nativo queda al lado, como `output/foto.native.mp4`. `--no-audio` deja el video en silencio.

Para probar 1080p vertical:

```bash
uv run klingtrix generate foto.jpg \
  --prompt "la cámara se acerca despacio" \
  --preset 1080 \
  --seconds 5
```

Ese preset tarda más y activa la carga del modelo por bloques.
