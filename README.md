# HistoSurg AR

**Live: https://glarki.github.io/HistoSurgAR/** (open it on a phone)

A brain floats in front of you and your phone is the pCLE probe. Phone companion to the
[HistoSurg microscope demo](https://glarki.github.io/HistoSurg/), made for the Hamlyn Winter School 2026
(Group 3) PechaKucha.

![Screenshot](assets/screenshot.jpg)

## What you do

1. **Aim** the beam at the brain. The beam is the pCLE fibre.
2. **Move closer**, or hold the button, to bring the tissue into focus. Far away the model says
   *uncertain* and shows three near-equal class bars. Close up it names the tissue.
3. **Hold still on viable tumour** to mark a biopsy site. The middle of the lesion is necrosis, which gives no diagnosis.
4. **Sweep across the edge** of the tumour. Every sharp reading is painted on the surface, and the white line
   that appears is the margin pCLE found.
5. **5-ALA** switches to fluorescence: the glow covers less than the tumour does.

The round-arrow button at the top puts the brain back in front of you if it started in a bad spot.

The menu has a contact-only model for comparison (it calls blurred tumour "healthy" and is sure of it),
the ground truth, an auto demo, and a reset.

## Three ways it runs

| Phone | Mode | The brain |
| --- | --- | --- |
| Android with ARCore, Chrome | WebXR `immersive-ar` | is fixed in the room: walk around it, walk up to it |
| iPhone (Safari has no WebXR), other Android | camera + motion sensor | stays in the middle: turning the phone turns your view around it |
| no camera or sensor, laptop | touch or mouse | drag to turn, pinch or scroll for distance |

`?demo` starts the auto demo, `?preview` skips the "made for phones" screen on a laptop.

## What is real and what is scripted

Real:

- **pCLE frames.** Ex-vivo pig brain at measured probe distances, from the
  [pCLE Regression Dataset](https://zenodo.org/records/7147878) (Xu, Roddan, Davids, Weld, Xu, Giannarou;
  MICCAI 2022; CC BY 4.0). The frames get darker with distance because that is what a confocal probe does.
- **Brain surface.** FreeSurfer `fsaverage6` pial surface with its sulcal depth map, fetched through nilearn.
  It is an average of healthy adults, not a patient.

Scripted:

- The lesion, its position, the necrosis, the margin and the fluorescence are invented.
- Classes and percentages come from a formula, no classifier runs in the page. The three pig-brain videos are all
  healthy white matter; which one stands for which class was chosen by eye.
- Distances are scaled. The phone's distance to the brain (21 to 60 cm) stands in for a probe distance of 12 to 312 µm.

## Files

- `index.html`, `css/style.css`, `js/app.js`, `js/brain-shader.js`: the page, no build step.
- `assets/brain.bin`: mesh and per-vertex tissue values. `assets/pcle_*.jpg`: one frame per distance level.
- `tools/build_brain.py`, `tools/build_pcle.py`: rebuild the assets (numpy, opencv, nilearn).
  `build_pcle.py` reads only the frames it needs from the 4.4 GB archive, through range requests.
- `vendor/`: three.js r170 and three-mesh-bvh 0.9.18, both MIT.

```
~/.venvs/hws2026/bin/python tools/build_brain.py
~/.venvs/hws2026/bin/python tools/build_pcle.py
python3 -m http.server 8766      # then open http://127.0.0.1:8766/?preview
```

## Team

Hela Hałas, Micol Bracco, Leon Kehler, Gijs Luijten.
