# Academic homepage and CV

The public CV is maintained in `cv/jaemin-sim.yaml` using [RenderCV](https://docs.rendercv.com/). The Quartz homepage stays in `content/index.md`; the existing research notes, posts, and project pages keep their paths.

## Update the CV

Edit the YAML, then run from the repository root:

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

Outputs: `content/cv.md` (generated, ignored), `.cv-build/jaemin-sim-cv.pdf` (generated, ignored), and the deployed `/cv` and `/cv.pdf`. The PDF is copied only into Quartz's build output, not committed.

The GitHub Pages workflow renders and verifies the CV on every deployment. The Research Note Check workflow renders and verifies the actual public site on relevant pull requests.

## Editorial policy

Use only publishable research and verified bibliographic details. The initial education record uses the current SNU affiliation and the publicly indexed 2023 chemistry thesis. Verify missing undergraduate history, enrollment dates, award title/date, and any additional publications before adding them. Do not expose private repositories or unreleased results. The homepage's short project highlights are editorial selections; the YAML is the canonical source for the full CV.

Sources:
- [ACS publication](https://doi.org/10.1021/acs.jcim.5c02591)
- [National Assembly Library master's thesis](https://dl.nanet.go.kr/detail/KDMT12023000034059)
- [CASP16](https://predictioncenter.org/casp16/) and [BA-Pred](https://github.com/eightmm/BA-Pred)
