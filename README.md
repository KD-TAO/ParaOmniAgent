# ParaOmniAgent project page

A static research homepage. No build step, dependencies, or external services.

## Preview

Run from this directory, then open http://localhost:8000:

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

## Maintain

- Edit paper details, authors, abstract, benchmark values, and the citation area in `index.html`.
- Edit presentation in `styles.css`; `script.js` handles figure enlargement.
- Replace the Paper status label when its public URL is available. The Code button links to `https://github.com/KD-TAO/ParaOmniAgent`.
- The teaser, framework, training, and three `tokens-*.webp` assets are rendered from the original manuscript figures. `logo.webp` is the original paper mascot.
- The results tables display 13 settings across 10 benchmarks. Preserve each row's benchmark, setting, and metric when updating values.
- `assets/paraomniagent-demo.mp4` is the 1920×1080, 60 fps demo. It plays before the abstract with native controls, muted autoplay, inline playback, and looping. It has no audio track.
- Token reductions use `1 - All / Base`, calculated from the plotted averages. `All` includes every sub-agent; `Main` is not the total. Do not derive percentages from the rounded reduction ratios.

The abstract follows the manuscript. The motivation distinguishes sampling limitations, the perception bottleneck, and the context-memory bottleneck. The citation displays `coming soon` until the paper is released.

This directory is the self-contained site root. Keep CSS, JavaScript, image, and video URLs relative so the site also works under a repository path prefix.

## Asset sources

Institution logos are stored locally, with their original colors and proportions. Asset sources:

- [Westlake University](https://en.westlake.edu.cn/images/header_icon_color.png)
- [Zhejiang University](https://www.zju.edu.cn/_upload/article/images/b3/3e/4d14d4c54f638bfeac3d775ce621/fffe781e-e322-42e4-bf42-7704b32a2e7a.png)
- [ENCODE Lab](https://westlake-encode-lab.github.io/assets/img/EncodeLab_icon.svg)
- Qwen: the original paper assets.
- [The Chinese University of Hong Kong](https://www.cuhk.edu.hk/english/images/cuhk_logo_2x.png?20221027)
- [Fudan University](https://www.fudan.edu.cn/_upload/tpl/00/06/6/template6/images/logo.png)
