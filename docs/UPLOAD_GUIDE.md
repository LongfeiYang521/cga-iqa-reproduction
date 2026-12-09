# 数据可得性声明（替换稿件 P111，待仓库链接确定后使用）

## 英文版（双盲阶段用匿名链接）

**Code and Data Availability**

The generation and evaluation scripts, result tables, reference-disjoint split definitions, seed lists, and feature-cache indices that support the findings of this study are available at [ANONYMOUS REPOSITORY URL]. The generator version, prompt set, sampling parameters, and split definitions are documented with the release so that the generated pools and all reported runs can be rebuilt from fixed seeds. The IQA datasets and pretrained CLIP weights are not redistributed and remain subject to their original licenses; acquisition sources are listed in the repository README.

---

## GitHub 上传步骤（供你本人操作）

1. 在 GitHub 新建仓库，建议名称：`cga-iqa-reproduction`（匿名阶段可用临时名或组织账号）
2. 本地进入复现包目录：
   ```bash
   cd "C:/Users/hp/WorkBuddy/2026-11-30-19-24-57/CGA_IQA_复现包_20261209"
   ```
3. 初始化并推送：
   ```bash
   git init
   git add .
   git commit -m "Initial release: CGA-IQA reproduction package"
   git remote add origin https://github.com/[你的账号]/cga-iqa-reproduction.git
   git branch -M main
   git push -u origin main
   ```
4. 双盲阶段：投稿系统里填匿名链接（可用 Zenodo anonymous record 或临时私有仓库 + 审稿人访问链接），正式接收后再换成公开永久链接
5. 建议同时创建 Zenodo 存档获取 DOI（GitHub 仓库 → Zenodo → DOI），JEI 更接受 DOI

## 上传前检查清单

- [ ] 仓库内无数据集文件、无 CLIP 权重文件（只有脚本和结果表）
- [ ] 所有脚本无硬编码的个人路径（当前脚本里 `/mnt/workspace/genaug/` 是实例路径，README 已说明，保留即可）
- [ ] README 的 citation 段在接收后补 DOI
- [ ] LICENSE 已加（MIT for code）
- [ ] requirements.txt 已加
- [ ] 双盲阶段作者信息不在仓库里（当前包内无作者姓名，符合要求）

## 当前包内文件统计

见 `docs/FILE_MANIFEST.md`。当前约 30 个脚本 + 13 个结果文件 + 4 个文档，总体积很小（< 3 MB），GitHub 直接推即可。
