```markdown
# Blooming Particle Bouquet

An interactive 3D OpenGL floral bouquet rendered with `pygame` and `PyOpenGL`, featuring a stippled/granulated particle-mesh look, an animated Blue Morpho butterfly with bokeh trail, ambient floating motes, audio playback sync, and alternating zigzag calligraphy lyrics.

## Features

* **3D Floral Bouquet (VBO-accelerated)**
  * Custom procedural meshes for lilies, violet/magenta tulips, yellow buds, blush/mauve rose buds, stems, foliage, lace wrap, liner, and ribbon.
  * Toggleable stippled/granulate shading (`G`) and soft radial vignette (`V`).
* **Animated Butterfly & Particle Trail**
  * Procedural Blue Morpho wing texture (or custom `morpho.jpg` / `morpho.png` / `image_80fe13.jpg` if placed in the project folder).
  * Segmented body, curved antennae, flapping wing animation, and trailing bokeh motes.
* **Audio-Synced Lyrics**
  * Plays `song.mp3` (or `.wav` / `.ogg`) from the project directory via `pygame.mixer.music`, falling back gracefully to an internal clock if no audio file is present.
  * Displays one line at a time in an alternating left/right zigzag across the bouquet using the **Runethia** calligraphy font (with italic script fallbacks).
  * Long phrases wrap automatically into extra lines at full `64px` font size, starting near the top of the viewport so nothing clips off-screen.
  * Soft additive glow halo and subtle dark backing pills keep lyrics readable over blooms and particles.
  * Beat-synced bouquet pulse and bottom rhythm bars.

## Project Structure

Place optional assets in the same directory as your Python script (or inside a `fonts/` subfolder for the font):

```text
.
├── bouquet.py          # Main script (v4.11)
├── song.mp3            # Optional audio track (.mp3, .wav, or .ogg)
├── Runethia.ttf        # Optional calligraphy font (.ttf or .otf)
└── morpho.png          # Optional custom butterfly wing texture (morpho.jpg / morpho.png)
```

## Requirements

* Python 3.8+
* `numpy`
* `pygame`
* `PyOpenGL`

Install dependencies with:

```bash
pip install numpy pygame PyOpenGL
```

## Running

```bash
python bouquet.py
```

## Controls

| Key | Action |
| :--- | :--- |
| **`SPACE`** | Pause / resume animation and audio |
| **`T`** | Print the current song timestamp to the terminal (for syncing `LYRIC_CUES`) |
| **`G`** | Cycle granulate intensity (`Balanced` → `Strong` → `Heavy` → `Off`) |
| **`V`** | Toggle radial vignette overlay |
| **`L`** | Toggle lyrics and rhythm bars |
| **`ESC`** | Quit |

## Syncing Lyrics to Your Audio

1. Place your audio file next to the script and set `AUDIO_FILE = "your_file.mp3"`.
2. Run the script and listen to the track.
3. Press **`T`** each time a new lyric line begins—the exact timestamp (in seconds) will print to your terminal.
4. Update `LYRIC_CUES` in the script with those `(start_sec, end_sec, "lyric line")` tuples:

```python
LYRIC_CUES = [
    (0.00,  5.60, "How could this mean anything, anything else"),
    (5.60, 10.60, "When all I dream of is your eyes"),
    (10.60, 15.60, "All I long for is your touch"),
    (15.60, 22.80, "And, Darlin', something tells me it's enough, hmmm"),
    (22.80, 27.20, "You can say that I'm a fool"),
    (27.20, 31.60, "And I don't know very much"),
    (31.60, 38.00, "But I think they call this love..."),
]
```

> **Tip:** If your audio track is longer than the lyric snippet and loops, make sure `track_len_sec` in `get_audio_time()` matches your full audio duration so timestamps stay aligned across loops.
```