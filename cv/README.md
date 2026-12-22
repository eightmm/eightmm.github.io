# Academic homepage and CV

The public CV is maintained in `cv/jaemin-sim.yaml` using [RenderCV](https://docs.rendercv.com/). The Quartz homepage stays in `content/index.md`. The existing research notes, posts, and project pages keep their paths.

## Update the CV

Edit the YAML and keep the short introduction and links in the homepage in sync. Run the following from the repository root.

```sh
python3.12 -m venv .cv-build/venv
source .cv-build/venv/bin/activate
python -m pip install -r cv/requirements.txt
npm ci
npx quartz plugin install
node scripts/patch-explorer-sidebar.mjs
node scripts/self-alias-guard.mjs --write
python scripts/render-cv.py render
npx quartz build
python scripts/render-cv.py publish
```

The Markdown page `content/cv.md` is generated before Quartz scans the site. Leave it out of commits and keep it visible to Quartz. Its file discovery honors `.gitignore`, so ignoring this page would also remove it from the site. The PDF and Typst intermediates stay under `.cv-build/`. The publish step checks both HTML pages and copies the PDF to the build output.

The Research Note Check workflow runs these steps on pull requests. GitHub Pages uses the same build for [the homepage](https://eightmm.github.io/), [the web CV](https://eightmm.github.io/cv) and [the PDF](https://eightmm.github.io/cv.pdf). Check the PDF visually when changing the layout or adding entries.

## Public records

- [Ministry announcement naming the award recipient](https://www.bioin.or.kr/board/division/331851), [competition brief](https://dacon.io/competitions/official/236518/overview/description) and [Yonhap coverage](https://www.yna.co.kr/view/AKR20251218052600017)
- [MS thesis and degree record](https://dl.nanet.go.kr/detail/KDMT12023000034059) and [researcher profile](https://orcid.org/0009-0003-3905-1710)
- [BA-Pred, RMSD-Pred and the CASP16 result](https://doi.org/10.1021/acs.jcim.5c02591), [2025 review](https://doi.org/10.1016/j.sbi.2025.103020), [2024 paper](https://doi.org/10.1186/s13321-024-00912-2) and [LEN-Seek preprint](https://doi.org/10.64898/2026.08.14.744759)
- [CASP17 abstracts, groups 172 and 129](https://predictioncenter.org/casp17/abstracts_browser.cgi), [CASP16 abstract, p. 140](https://predictioncenter.org/casp16/doc/CASP16_Abstracts.pdf#page=140), [134th KCS poster PHYS.P-108](https://d11dbvc62xodqh.cloudfront.net/kcs/conf/pastConf/134/Proceedings.pdf#page=626) and [129th KCS poster PHYS.P-105](https://d11dbvc62xodqh.cloudfront.net/kcs/conf/pastConf/129/Scientific_Program.pdf#page=109)

Keep preprints separate from journal articles. Use only confirmed academic records, public project links and professional contact details.
