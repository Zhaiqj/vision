# VISION 版本规范

## 从哪里继续

先读 AGENTS.md 和 PROGRESS.md。运行 git fetch origin --tags、git status -sb、git branch -avv 和 git log -5 --oneline。保留本地修改，从 origin/main 创建 feature/主题 或 fix/主题。按任务提交，功能分支保留开发轨迹，main 保存集成成果，标签固定快照，Release 记录可复现的体验和限制。

## 发布步骤

1. 核对 origin 为 Zhaiqj/vision。用户仅要求推分支时止于分支。获得完整发布指令后，按 v主.次.修订 编号。新增能力递增次版本，兼容修复递增修订号，破坏性变更递增主版本，候选版本加 -rc.1 并标记预发布。
2. 运行 [交接文档](../PROGRESS.md) 的检查。核对 git diff --check、暂存文件、模型来源、界面验收和工作区状态。撰写 docs/releases/版本号.md，包含变化、体验路径、验证、限制和恢复方法。
3. 用 git ls-remote --heads --tags origin 和 gh release list 检查冲突。推送明确命名的分支。集成 main 优先用 git merge --ff-only，存在分叉或保护规则时走 PR，集成后复验。不得覆盖远端新工作。
4. 在核实过的集成提交上用 git tag -a 创建附注标签，只推该标签。用 gh release create 配合 --verify-tag 和 --notes-file 发布，或用 GitHub 网页选择同一标签。首次使用网页创建标签时记录标签类型。不要发布凭据、模型权重或本机依赖。
5. 用 git rev-parse 和 git ls-remote 对照标签最终指向的提交，检查 Release 的 tagName、isDraft、isPrerelease 和 URL。记录分支、提交、标签及 Release 链接。遇到网络错误先查远端。标签已存在且 SHA 相同时复用，指向不同提交时改用新版本号。发布失败只重试缺失环节。

## 从旧版本迭代

在仓库根目录执行 git worktree add -b experiment/alternate ../vision-alternate v0.2.0 保留当前目录，再按 README 安装依赖。修复线上问题使用新提交及新版本，保留历史标签。
