---
title: Jaemin Sim · 심재민
description: Jaemin Sim is a PhD candidate at Seoul National University working on protein–ligand docking and binding affinity prediction.
---

**PhD candidate · Seoul National University**

Molecular Medicine and Biopharmaceutical Sciences · Advised by Prof. Juyong Lee

[[cv|Academic CV]] · [CV (PDF, 2 pages)](https://eightmm.github.io/cv.pdf) · [Email](mailto:sjm0775@snu.ac.kr) · [Google Scholar](https://scholar.google.com/citations?user=3Wrf_IwAAAAJ) · [ORCID](https://orcid.org/0009-0003-3905-1710) · [GitHub](https://github.com/eightmm) · [LinkedIn](https://www.linkedin.com/in/%EC%9E%AC%EB%AF%BC-%EC%8B%AC-4abb0b248)

I study how small molecules bind to proteins. I use geometric deep learning to predict the binding pose and affinity of a ligand, and I build docking software to screen candidate molecules. I earned my BS (2021) and MS (2023) in Chemistry at Kangwon National University. My master’s research focused on predicting binding affinity from 3D structures using graph neural networks.

## Research highlights

- **[BA-Pred and RMSD-Pred](https://doi.org/10.1021/acs.jcim.5c02591)** estimate how tightly a ligand binds and how close its predicted pose is to the experimental structure. BA-Pred placed **second in CASP16** for ligand binding affinity prediction.
- **[EFF-Dock](https://github.com/eightmm/EFF-Dock)** uses SE(3) flow matching to place ligand fragments. **[FerrumDock](https://github.com/eightmm/FerrumDock)** explores how to run molecular docking efficiently on CPUs and NVIDIA GPUs using Rust.
- **[Mosaic-PL](https://predictioncenter.org/casp17/abstracts_browser.cgi?action=stream_pdf&id=104)** and **[CASP17-Agent](https://predictioncenter.org/casp17/abstracts_browser.cgi?action=stream_pdf&id=102)** combine co-folding, structural templates and docking to predict ligand poses.

## Honors and competitions

**[과학기술정보통신부 장관상](https://www.bioin.or.kr/board/division/331851)** · Boost up AI 2025 신약 개발 경진대회 최우수상 · 2025년 12월 19일

My model for predicting which compounds inhibit CYP3A4 received the **Minister’s Award** from Korea’s Ministry of Science and ICT. The [competition](https://dacon.io/competitions/official/236518/overview/description) drew 1,268 participants.

My team won **first place** in the group project at the **21st KIAS Protein Folding Winter School** in 2024. That year, I also received a **Teaching and Research Support Scholarship** at Seoul National University.

## Teaching and research computing

In the **LAIDD Mentoring Project** (2023), I helped a team use graph neural networks for virtual screening and prepare a research poster. For the **AI Summer School on Protein Interaction Prediction** (2025), I set up the cloud environment and wrote a Jupyter notebook for rescoring docked poses.

At Seoul National University, I have mentored undergraduate researchers and assisted with courses in pharmaceutical statistics, data science and bioengineering. I also manage Slurm clusters and support the College of Pharmacy GPU Portal.

[[cv|Full CV, publications and conference posters]] · [[research/index|Research]] · [[projects/index|Projects]]

## Research Notes

AI, computational biology, research infrastructure를 정리하는 개인 연구 블로그입니다. 글, 개념 노트, 논문 메모, 프로젝트 기록을 서로 연결해 장기적으로 다시 찾을 수 있게 만듭니다.

## Main Areas

| Area | Use For |
| --- | --- |
| [Agents](/agents) | LLM agent concepts, product features, tools, workflows, verification |
| [AI](/ai) | machine learning, architectures, learning methods, generative models, evaluation, systems |
| [Math](/math) | formulas and mathematical tools needed to read AI notes |
| [Computational Biology](/molecular-modeling) | focused notes on biological objects, sequence-based modeling, molecular and ligand modeling, interaction modeling, and structure-based workflows |
| [Infra](/infra) | hardware, GPU, HPC, storage, reproducibility, server operations |
| [Research](/research) | public research questions, hypotheses, method comparisons, and synthesis notes |
| [Projects](/projects) | public artifacts, implementations, design decisions, workflows |
| [Papers](/papers) | curated paper notes and reading utilities |
| [Posts](/posts) | reader-facing essays and topic maps |

## Content Groups

| Group | Area | 역할 |
| --- | --- | --- |
| Foundation | [AI](/ai), [Math](/math), [Computational Biology](/molecular-modeling), [Infra](/infra), [Agents](/agents) | 전반적인 설명과 오래 남는 개념 |
| My Work | [Research](/research), [Projects](/projects) | 내 연구 질문, 아이디어, 구현물, 운영한 workflow |
| Reading and Writing | [Papers](/papers), [Posts](/posts) | 논문 리뷰, 읽기 기록, 외부 독자를 위한 글 |

## Research와 Projects 구분

| Area | 중심 질문 | 예시 |
| --- | --- | --- |
| [Research](/research) | 어떤 공개 가능한 질문, 가설, 아이디어를 탐색하는가? | research direction, hypothesis, method comparison, experiment idea |
| [Projects](/projects) | 무엇을 실제로 만들고 운영하거나 공개 산출물로 남기는가? | pipeline, tool, blog/wiki system, runbook, reproducible artifact |

Research는 아이디어와 질문의 공간이고, Projects는 구현과 산출물의 공간입니다. 하나의 일이 둘 다 가질 수는 있지만, 페이지의 중심이 hypothesis면 Research, artifact면 Projects에 둡니다.

## 최근 Research Notes

- [[papers/generative-models/flow-matching-rl|Controllable Molecular Generation with Fine-Tuned Flow Matching]]
- [[papers/sbdd/neat-pocket|NEAT-POCKET — Pocket-Conditioned Autoregressive 3D Molecular Generation]]
- [[papers/protein-modeling/backflip-2|BackFlip-2 — Predicting Directional Flexibility in Proteins]]
- [[papers/sbdd/adaptiveflow|AdaptiveFlow — Adaptive Ultra-Large Virtual Screening]]
- [[papers/sbdd/surfspec|SurfSpec — Off-Target-Agnostic Specificity by Geometric Mismatch]]
- [[papers/architectures/equivariant-sheaf-neural-networks|Equivariant Sheaf Neural Networks]]

## 최근 글

- [[posts/essays/ai-wiki-map|AI Wiki를 어떤 축으로 나눠 볼 것인가]]
- [[posts/essays/blog-and-wiki-workflow|블로그와 위키를 같이 쓰는 방식]]
- [[posts/essays/wiki-to-post-workflow|Wiki에서 Post로 승격하는 방식]]
- [[posts/essays/structure-based-modeling-map|구조 기반 모델링을 어떻게 정리할 것인가]]
- [[posts/workflows/blog-writing-guide|블로그 글 작성 가이드]]
- [[posts/workflows/topic-roadmap|글감 로드맵]]

## 읽는 경로

- AI 기본기: [[math/index|Math]] -> [[ai/machine-learning|Machine learning]] -> [[ai/architectures|Architectures]] -> [[ai/learning-methods|Learning methods]] -> [[ai/evaluation|Evaluation]] -> [[ai/systems|Systems]]
- Protein sequence route: [[molecular-modeling/sequence-based|Sequence-based modeling]] -> [[molecular-modeling/proteins|Proteins]] -> [[concepts/protein-modeling/index|Protein modeling concepts]]
- Computational biology: [[molecular-modeling/index|Computational Biology]] -> [[molecular-modeling/entities|Objects and entities]] -> [[molecular-modeling/sequence-based|Sequence-based modeling]] -> [[molecular-modeling/molecular-ligand|Molecular and ligand modeling]] -> [[molecular-modeling/interactions|Interaction modeling]] -> [[molecular-modeling/structure-based/index|Structure-based modeling]]
- Agents: [[agents/index|Agents]] -> [[agents/core/agent-loop|Agent loop]] -> [[agents/verification/verification-loop|Verification loop]]
- Infra: [[infra/index|Infra]] -> [[infra/hardware/memory-hierarchy|Memory hierarchy]] -> [[infra/hpc/job-lifecycle|HPC job lifecycle]] -> [[infra/reproducibility/run-record|Reproducible run record]]
- Papers: [[papers/index|Papers]] -> [[papers/workflows/paper-review-workflow|Paper review workflow]] -> [[papers/workflows/reading-status|Reading status]]
- Projects: [[projects/index|Projects]] -> [[projects/project-note-format|Project note format]] -> [[projects/llm-wiki-blog|LLM Wiki blog]]

## 운영 방식

글은 생각의 흐름을 정리하고, 개념·논문·모델 구조·평가 방법은 서로 연결된 노트로 축적합니다.

예를 들어 docking 글은 [[molecular-modeling/index|Computational Biology]]에서 시작해 [[molecular-modeling/structure-based/index|Structure-based modeling]], [[molecular-modeling/structure-based/protein-ligand-docking|Protein-ligand docking]], [[concepts/sbdd/scoring-function|Scoring function]], [[papers/sbdd/posebusters|PoseBusters]] 같은 내부 노트로 이어집니다.

작성 방식은 [[posts/workflows/blog-writing-guide|블로그 글 작성 가이드]]에 정리하고, 앞으로 풀어낼 글감은 [[posts/workflows/topic-roadmap|글감 로드맵]]에서 관리합니다.

Wiki note를 한글 글로 승격하는 기준은 [[posts/essays/wiki-to-post-workflow|Wiki에서 Post로 승격하는 방식]]과 [[agents/workflows/content-promotion-workflow|Content promotion workflow]]에 둡니다.
