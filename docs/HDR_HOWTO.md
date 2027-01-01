# HDR with the MiniMax H3 Suite - how-to

Everything is inside the Suite (menu **MiniMax H3 / HDR**). Example workflows are in `workflows/hdr/`.
To find a node, double-click the canvas and type **H3 HDR** (e.g. "H3 HDR · Log Decode", "H3 HDR Dataset · Make Pairs").
Values: scene-linear Rec.709, **1.0 = diffuse white**; brighter things are simply bigger numbers (10 = 10x white).
The H3 model sees HDR through one curve, **diffhdr_log_16384** (holds up to 16384x white).

## 1. Install
1. Close ComfyUI.
2. Replace `ComfyUI/custom_nodes/ComfyUI-MiniMaxSuite` with the folder from the zip (keep a copy of the old one).
3. Start ComfyUI. Nothing new needs installing: EXR, video and downloads use what ComfyUI already has.
   (Only if a save node says "this OpenCV cannot write EXR" run `pip install OpenEXR` in ComfyUI's Python.)

## 2. SDR video -> HDR EXR (workflow `a_sdr_to_hdr_exr.json`)
1. Load your SDR clip. Frame counts must be 17k+5 (22, 39, 56 ... 124); draft size 1344x768.
2. The HDR IC-LoRA turns it into a log-coded HDR clip (the SDR clip is `<Video 1>`).
3. **HDR Log Decode** turns the log picture back into linear light (values above 1.0 survive).
4. **HDR Bias Correct** removes the H3 VAE's small darkening (table editable; defaults measured in your
   `H3_HDR_Range_Comparison.xlsx`).
5. **HDR Save EXR Sequence** writes half-float EXR (ZIP), never clipped. **HDR Tonemap Preview** only shows a picture.
Optional: **HDR Gamut Convert** (Rec.2020 / ACEScg), **HDR Save HDR10 Video** (PQ, 203-nit paper white), **HDR Save
Log 16-bit** (16-bit PNG / TIFF of the log picture).

## 3. 4K: add Open-H3 Regenerate (workflow `b_sdr_to_hdr_regen4k.json`)
Regenerate STD makes a 4K SDR version of the same clip. **HDR Gain Map Join** puts the HDR brightness of the draft
onto the 4K picture: gain = HDR / (4K picture, shrunk to draft size), smoothed up to 4K along the 4K picture's edges.

## 4. Build a training set (workflow `c_dataset_build.json`)
1. **Fetch Poly Haven** (free CC0 HDRIs; choose category, resolution, how many) or **Fetch Hugging Face** (a dataset
   repo, with a size cap in GB). Downloads run in the background, can be cancelled, and skip what is already there.
2. **HDRI -> Clips** turns each panorama into short camera moves (pan / tilt / push) as EXR clips at 1344x768.
3. **Make Pairs** writes, per clip: the SDR control video (what a camera would have clipped), the log-HDR target
   video, a caption and a line in `meta.jsonl`.

## 5. Train the HDR IC-LoRA (workflow `d_train.json`)
Training runs through **ai-toolkit** (ostris). An ai-toolkit copy from before its MiniMax H3
support is too old: open a terminal in your ai-toolkit folder and run `git pull` once. ai-toolkit already does what this LoRA needs - the SDR clip
is a reference video and only the HDR target is learned (checked in its code). **HDR Train IC-LoRA** writes the
training settings, starts ai-toolkit in the background, shows the log and the loss curve, and resumes after a stop.
The example workflow ships with **dry_run on**: the first run only checks everything and writes the settings file.
Turn dry_run off to train. Training runs in the background, so the ComfyUI queue is not blocked; cancel it from the
jobs panel.

## 6. Check the result (workflow `e_eval.json`)
**HDR Eval Report** compares decoded HDR with the ground truth and prints the error in stops for each brightness band
(the same table as the H3HDR test node).

## 7. Make HDR that matches the SDR picture exactly
Use **HDR Gain Map Join**. Put the SDR clip on `regen` and the decoded H3 HDR render on `draft_hdr`. No HDR render? Put the
SDR clip on both and set `highlight_detail` to **off**.

| You want | `hybrid_mode` | Then |
|---|---|---|
| Linear light for comp | `match_sdr_scene` | Save EXR Sequence, `undo_aces_view` off |
| A video for an HDR screen | `match_sdr_display` | Save HDR10 Video, `paper_white_nits` = `sdr_white_nits` |

Set `sdr_view` to how the SDR clip was made: sRGB, BT.1886, or ACES for clips written by Nuke with "Output - Rec.709".

- **match_sdr_scene**: look at the result through the same view and you get the input picture back. Brightness, contrast, grade
  and colour are the input's. The HDR render adds light only inside clipped pixels (`clip_level`). It starts from zero where
  the picture runs smoothly into the clipped area, so a render with another contrast or level leaves no outline. A hard edge
  in the picture itself (a window in a dark wall) stays a hard edge.
- Clipped channels come back as full white. With `clip_level` 0.985 that can be 3 codes of 255 brighter than the input; with
  **1.0** every pixel comes back exactly. Without a render nothing is added at all.
- ACES view: the render adds light only where all three channels are clipped. The other channels still tell the light there.
- **match_sdr_display**: everything up to `highlight_knee` has the nits (luminance) of the SDR screen, also strong colours and
  clipped ones. Only brighter parts grow, smoothly, up to `peak_nits`, with the same hue. Pure red is only 21 nits on a
  100-nit screen: lower the knee if neon or fire must grow.
- With a render connected, white that the render does not make brighter reaches 316 nits of 1000: the render's own highlights
  use the rest. With `highlight_detail` **off**, white goes to `peak_nits`.
- `smooth_steps` removes 8- and 10-bit banding by less than half a code value, so rounding gives the input back.
- Blown areas that compression left slightly below white: lower `clip_level` (for example 0.95), or they stay flat. The same
  goes for a noisy sky that flickers around the clip level: every pixel below it pins the light to the input.

Measured on synthetic pictures (CPU, 2027-01-01; error in 16-bit steps, 257 steps = one 8-bit code):

| View | Error in float32, steps not smoothed | Extra error of a half-float EXR |
|---|---|---|
| sRGB | max 0.01 | max 10 |
| BT.1886 | max 0.01 | max 48 |
| ACES | mean 0.1-0.6; 99.9 % of pixels under 14; worst pixel 942 (0.005 % of pixels above half an 8-bit code) | up to about 920 in very saturated colours: save ACES clips as **float32** |

Time for one 4K frame: 1-5 s (sRGB, BT.1886) or 7-17 s (ACES; very colourful pictures take longest). ACES never shows pure black: code 0 comes back 14 steps higher.

Measured on a real film shot (3 frames, 768x768, fire in front of a head; the true light is the camera EXR):

- The ACES movie of the shot, no render: median error at most 0.016 stops in every brightness band (decoded as sRGB it is 0.34-1.04 stops).
  Seen through the view again: mean 0.02, worst pixel 2.2 codes of 255.
- The same shot overexposed by 1.5 stops and clipped to 8 bit, with a real H3 HDR render: blown areas above white are 0.08 stops off (median),
  0.56 without the render. Pixels outside the blown areas are bit-identical with and without it.
- Overexposed by 3 stops (90 % of the picture blown) the render helps little: 1.4 stops off instead of 1.6.

**Known limit:** where only some channels are blown (edges of flames), the colour can turn green in small patches. If the render shows
another shape than the picture (other hair), its outline can show in the blown area. Look at both before delivery.

Not tested yet: a look on a real HDR screen.

## What was tested, and what was not
- Tested on this computer with made-up (synthetic) pictures: the curve round trip (error < 0.0001 relative from
  0.001x to 16384x white), EXR keeps values above 1, the bias table, gamut, PQ, the gain-map join, file writing.
- **Not tested here**: anything that needs the real H3 model, your LoRA, a GPU, a real download or a real training
  run. Picture quality is therefore not verified yet.
- The `comfyui-diffhdr` folder you mentioned is not on this computer; the curve comes from your H3HDR-Test
  `hdr_math.py`, as you asked.
- The HDR Prompt template you mentioned was not in the message; the node has a default you can edit.
