# Paper 7 (`PH-CCM`) 顶刊投稿操作与战略指南 (`SUBMISSION_GUIDE.md`)

> **现状总览**：除个人实名与资助信息（均已集中标注为 `TODO(PERSONAL_INFO)`）外，全套**统一 NVIDIA A100-SXM4-80GB 严格 FP32 实验（含 10 种子追踪、5 种子 `N=1,000,000` 形式化复现、`N=400,000` 帕累托前沿、`n=256` 扩预算 `12.89%` 非空泛认证）**、13 页 `IEEEtran` 主稿 PDF、多顶刊 Cover Letter / 元数据 / Highlights、Colab 复现 Notebook 与公开开源仓库均已准备就绪。  
> - **公开代码仓**：[`https://github.com/dashitongzhi/PH-CCM`](https://github.com/dashitongzhi/PH-CCM)  
> - **13 页 `IEEEtran` 主稿 PDF**：[`PH-CCM_Certified_Contraction_Control_IEEE.pdf`](PH-CCM_Certified_Contraction_Control_IEEE.pdf)  
> - **Cover Letter（IEEE TAC 主投 + Automatica / TCST 切换说明）**：[`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md)  
> - **投稿系统元数据 / 摘要 / 声明 / Automatica Highlights**：[`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)

---

## 一、投前 3 分钟替换个人实名信息

全局检索 `TODO(PERSONAL_INFO)` 即可定位全部待填位置（没有任何硬编码姓名或私人邮箱残留）：

```sh
grep -rn "TODO(PERSONAL_INFO)" /Users/kral/Paper/Paper7_PH-CCM_Certified_Contraction_Control
```

需要替换的 5 个位置：
1. [`manuscript/main.tex`](manuscript/main.tex) 第 42–53 行：`\markboth` 期刊名与 `[Author Surname]`、`\author{[Author Full Name]}`、`[Grant / Funding Agency]`、单位/邮箱/ORCID（文末第 459–463 行还有可选的 `IEEEbiography` 注释块，按录用/终稿要求启用）。
2. [`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md)：日期、通讯作者姓名、职称/院系/学校/地址、邮箱与 ORCID。
3. [`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)：Funding 与 CRediT 贡献声明（若为单作者可直接删去合著提示）。
4. [`LICENSE`](LICENSE) 与 [`CITATION.cff`](CITATION.cff)：版权所有者与软件引用作者名、ORCID（也可保留 `"The Authors"`，在录用后更新）。

替换完成后，一键重编 PDF、校验一致性并同步 GitHub：

```sh
cd /Users/kral/Paper/Paper7_PH-CCM_Certified_Contraction_Control
PY_ENV="/Users/kral/Documents/Research/MAVS-Reliability-2026-11-05/.venv/lib/python3.12/site-packages"
PY="/opt/homebrew/bin/python3.12"
DYLD_HB="/opt/homebrew/lib:/opt/homebrew/Cellar/harfbuzz/15.2.0/lib"

PYTHONPATH="$PY_ENV" $PY -B src/make_assets.py && \
(cd manuscript && DYLD_LIBRARY_PATH="$DYLD_HB" TEXINPUTS="/Users/kral/.agents/skills/aris-paper-write/templates:" /opt/homebrew/bin/tectonic -Z search-path=/Users/kral/.agents/skills/aris-paper-write/templates --keep-logs main.tex && cp main.pdf ../PH-CCM_Certified_Contraction_Control_IEEE.pdf) && \
PYTHONPATH="$PY_ENV" $PY -B tests/smoke_test.py && \
DYLD_LIBRARY_PATH="$DYLD_HB" PYTHONPATH="$PY_ENV" $PY -B src/verify_paper.py && \
$PY -B ~/.agents/skills/humanizer-academic/scripts/humanizer_check.py manuscript/main.tex --original manuscript/main.tex

# 同步到 GitHub（若个人邮箱不想入公开历史，可先推送匿名预印版，或按需提交）
git add -A && git commit -m "chore: update author and submission metadata" && git push origin main
```

---

## 二、分层顶刊投递路线与适配分析

| 优先级 | 目标期刊 | 核心适配点与审稿口味 | 版面与系统提醒 | Cover Letter 与附件配置 |
|---|---|---|---|---|
| **首选主冲 (1st)** | ***IEEE Transactions on Automatic Control* (`IEEE TAC`)** | 控制理论第一顶刊；最看重 **Port-Hamiltonian 被动性 + 黎曼收缩度量 + 完整三层定理证明（$\delta$-ISS + 二阶 Weyl 球 + 宽度无关 PAC-Bayes）**，且本文 4 域含电网/四旋翼/PDE/生物网络，理论深度与验证维度契合 Regular Paper | `IEEEtran` 双栏 Regular Paper（当前 **13 页**，符合 12–14 页主流预算；`0.00 pt` 超框、`0` 欠满行/列、`0` 字体/书签警告） | 直接使用 [`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md) 与 §2 **Option A**（185 词紧凑摘要） |
| **同档并行首选 (1st alt.)** | ***Automatica* (Elsevier)** | 控制理论双雄之一，偏好极清晰的定理陈述、Riemannian contraction 与 passivity-based control (IDA-PBC 衔接) 以及有限样本统计保证对比 | Elsevier PaperPlaza / Editorial Manager 投稿系统；若外审转终稿需换 `autart` 模板并附 5 条 Highlights | 使用 [`DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md) §2 Option A（`<200` 词）与 §5 5 条 Highlights（全部 `<= 85` 字符） |
| **工程重器稳妥备选 (2nd)** | ***IEEE Transactions on Control Systems Technology* (`IEEE TCST`)** | 偏重可落地的实时工程控制与硬件算力证据；极其欣赏 **IEEE 39 节点电网短路故障、吊重四旋翼、$n=64\text{--}256$ 2D PDE 实时性（胜 NMPC `6.7x–10.4x`）及 `allow_tf32=False` 数值精度发现** | `IEEEtran` 双栏 13 页直接适用，将 Cover Letter 中的期刊名改写为 *IEEE TCST* 即可 | 使用 `COVER_LETTER_IEEE.md` 与 `DECLARATIONS_AND_METADATA.md` §2 Option B |

### 与工作区其余论文的投稿区隔与独立性
1. **100% 独立立意**：**PH-CCM (`Paper 7`)** 聚焦连续时间非线性系统的**确定性/有界扰动 Port-Hamiltonian 微分收缩控制与三层形式化稳定性认证**（动力学物理建模 + $\delta$-ISS + 二阶 Lipschitz + 百万状态 PAC-Bayes）。
2. **与 `Paper 6 (SB-CBF)` 及 `Paper 1–5, 8` 零重合**：Paper 6 研究随机 Itô SDE 下的 Schrödinger Bridge 概率安全屏障与发育生物细胞迁移/工程安全走廊；Paper 7 与所有兄弟论文**零共享数据集、零共享图表、零理论定理重合**，可完全独立并行投稿而无需担心重复发表或审稿池冲突。

---

## 三、高频顶刊审稿质疑与反驳口径速查

1. **Q1：为什么不与 $\alpha,\beta$-CROWN、dReal 或 SMT 验证器做全局对比？**  
   - **口径**：分支定界与 SMT 求解器在非线性复合神经网络上复杂度随状态维数 $n$ 呈指数爆炸，目前通常仅适用 $n \le 4\text{--}10$（第 II 节已引用 Fitzsimmons & Liu, 2024）。PH-CCM 将局部确定性验证（Theorem 2 二阶 Weyl 球 $L_{\mathcal{F}}^{(2)}$）与高维无维数灾难的统计学验证（Theorem 3 宽度无关分块 PAC-Bayes）结合，从而在 $n=30, 64, 128$ 乃至扩预算 $n=256$ 上同时给出严谨证书。
2. **Q2：Theorem 1 的 $\delta$-ISS 理论界（$20.4\text{--}1334.7$ @ $3\times$）比实测终端误差（$0.43\text{--}12.34$）宽 1–2 个数量级，是否过松？**  
   - **口径**：Theorem 1 采用全域最坏残差包络 $\Delta_m$ 与全局条件数放大因子 $\sqrt{\kappa_W}/\lambda_c$，未对建模误差与主测地方向的局部正交性做乐观假设（第 VIII 节已明确讨论局部化 $\Delta_m(x)$ 收紧途径）。即便在该最坏包络下，所有 $28$ 组 $0\times\text{--}3\times$ 压测实测点均严守在 Theorem 1 管内，且在强非线性 $3\times$ 64 维 PDE 下 PH-CCM 拿下全场最低终端误差（`1.798`）。
3. **Q3：在 `IEEE 39-Bus` 与 `2D PDE` 上，PH-CCM 的名义 RMSE 为何略高于无约束 `Standard-CCM`？**  
   - **口径**：图 8(d) 的 $N=400{,}000$ $R$-扫帕累托前沿实验定量回答了这一点：无约束网络依靠 $\mathrm{KL} > 2.5\times 10^6$ 甚至 $>3.9\times 10^6$ 的剧烈参数漂移换取 $<0.018$ 的名义 RMSE 优势，但在未见状态上的经验收缩违约率达到 **`100.00%`**、PAC-Bayes 保证彻底失效；而 PH-CCM 在 5 个独立种子、每域百万状态审计上全部严格保持 **`1.80%–3.91%`**（$<4\%$）的非空泛保证，并在欠驱动四旋翼任务上因抑制过拟合而领先 `Neural-Lyapunov` `78.9%`。
4. **Q4：五种子重复性是否仅是单种子偶然结果？$n=256$ 时固定预算为何饱和到 `100%`？**  
   - **口径**：我们在 A100 上把 5 种子重复性升级到了与主实验完全一致的 **`N=1,000,000, M=1,200`** 全量尺度（Table V），全部 **20 个（4 域 $\times$ 5 种子）** PH-CCM 审计均落在 `1.80%–3.91%`；此外针对定预算（$N_{\mathrm{id}}=140, 340$ 步）在 $n=256$ 处的容量上限，我们补充了扩预算验证（$N_{\mathrm{id}}=320, 680$ 步, $N=10^6$）：3 种子全部将百万状态经验违约从 `100.00%` 压至 `0.0002%–0.0006%`，首次在 $n=256$ 取得 **`12.89 ± 0.05%`** 的非空泛 PAC-Bayes 证书，并用实测指出进一步突破 $n>256$ 至 $<5\%$ 需用空间权重共享消除 $K_0 \in \mathbb{R}^{m\times n}$ 带来的 $O(mn)$ 结构 KL。
