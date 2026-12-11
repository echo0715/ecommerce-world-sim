# 电商经营 Benchmark：设计细化（草案 v0.3，2026-11-26：采用 E+ 新店设定，主榜按归一化成绩排名）

标记说明：**✓** = 本次调研中打开原文或官方页面核对过；**○** = 只见于摘要片段或二手来源，引用前请再核对；**✗** = 没有来源（规格里是假设），或来源不可信、不用。成本数字都是带假设的粗估。

---

## 0. 一句话定位

让"一整个 LLM 组织"在真实软件（的孪生）里**从零开一家美国电商公司**，经营约 3 个模拟年：第一天只有启动资金（$50 万）和一支按岗位分工的 agent 团队，没有商品、顾客、供应商和评价，只能看到外人也能看到的信息（v0.3 起新店第 0 天有对手水平的自然流量和一个起步认知，规格 v0.6 第 2 节）。agent 自己选品、找海外工厂或美国批发商、询价拿样、上架定价、投广告。外部世界由公开文献和公开数据校准、按 seed 生成多个世界，用规则开店基线和 oracle 做基线，成绩是期末清算净值减去按国债利率复利的启动资金，主榜按每个世界归一化后的成绩排名、美元成绩并列（5.1 节）。岗位都是 agent，不计工资；推理费用单独报告，不进利润。

真正的差异点只有三个，其余都是锦上添花：

1. **接口**：agent 只能在 Shopify / Slack / Gmail / ERP 这些软件里找状态、做动作、记账对账，没有 oracle 工具；并且把"用真实软件"相对"用函数工具"的代价（interface tax）量出来。
2. **世界**：每个参数都能追溯到公开来源；多世界、held-out seed、配对统计、基线齐全。两篇论文都没有做到。
3. **组织 × 时间**：组织结构是自变量（单人 vs 团队、同模型 vs 混合模型）；跑满至少两轮完整季节，才能测"第二年有没有比第一年学得更好"。

---

## 1. 两篇论文：借鉴什么，避开什么

| | MiniCorp (arXiv 2610.05912) | E-Commerce Bench (arXiv 2608.30730) | 本 benchmark |
|---|---|---|---|
| 目的 | 研究 agent 组织行为，顺带生成企业数据 | 单 agent 长程经营排行榜 | 组织级经营排行榜 |
| Agent | 多岗位常设角色，CEO 审批 | 单 agent | 多岗位，组织结构可切换 |
| 接口 | 每周数据导出 + SQL/Python + 固定决策目录 | 18 个自定义工具（带模拟耗时） | 软件孪生 + ERP，按岗位发权限 |
| 起点 | 新公司进场，对手先跑 26 周热身，新公司的商品没有历史、排名低 | 本金 ¥100,000，自己研究市场、开店（最多 4 家）、找供应商谈价；新店信誉开店时 0.5、首次结算后约 0.35（下限 0.15；关店后重开的店型从下限起） | 启动资金 $50 万，自己选品、找供应商、开店；对手先热身（借 MiniCorp） |
| 时长 | 26 周，周 tick | 365 天，日 tick | 约 3 年；世界日 tick，agent 周班次 + 事件唤醒 |
| 世界 | 有潜变量、对手、广告拍卖；需求权重以 Capitalism II 引擎默认值为中心、每个世界各自抽样（对 agent 隐藏） | 确定性需求公式，无对手，固定日期事件；参数表由真实电商平台的数据脱敏得到，随代码公开（Apache-2.0），原始数据不公开，参数追溯不到公开来源 | 公开文献/数据校准，多 seed 生成 |
| 测了几个模型 | 1 个（GPT-5.6-Sol） | 18 个 × 5 次 | 多模型 × 多世界，配对比较 |
| 基线 | 无 | 无 | do-nothing / OR 启发式 / 文献先验策略 / oracle |
| 指标 | 以行为分析为主（26 周扣广告后毛利约 $1.9k） | 年末总资产 ÷ 本金（最好 14.3×，90 次里 10 次破产） | 期末清算净值 − 按国债利率复利的启动资金 + 分职能诊断 |
| 作者自认的局限 | 没评估跨世界的鲁棒性 | 只有一个固定世界、样本小、工具调用成本不计入 | |

**值得借的：**

- MiniCorp：常设岗位 + 决策权限 + CEO 审批；世界有 agent 看不到的潜变量；公司入场前市场先跑 26 周（对手积累销量、评价、广告状态和排名，新公司进场时是冷启动）；拿模拟器的价格弹性和缺货后需求下降对照文献值（Bijmolt 2005 元分析的弹性、Anderson 2006 的缺货效应），只比方向和量级，没有重做原论文的估计；搜索漏斗用 ESCI + Amazon autocomplete；10 个冲击场景表。
- E-Commerce Bench：供应商谈判用"脚本状态机做决定、LLM 只负责措辞"；欺诈供应商；破产规则（连续 N 天现金为负）；工具调用有时间成本；给定相同动作序列则世界确定；在总资产之外报多个分项维度。

**不要宣称为创新的**（已有工作做过，审稿人会指出）：日 tick、广告拍卖、自适应对手、冲击事件、供应商欺诈与谈判、CEO 审批；**从零开店、自己选品和找供应商**（E-Commerce Bench）；**新公司进场时对手已有历史、靠广告冷启动**（MiniCorp）；**从一笔启动资金开始长期经营一门生意**（下表各项）。
- 之前的"接手一家老店"是我们自己加的设计，不是从两篇论文来的。改成从零开店后，起点和两篇论文一致，差异点仍然是上面那三条（接口、有出处的世界、组织 × 时间）。

**其他"从一笔钱开始经营"的 benchmark**（2026-11-24 取证，起始条件和计分）：

| 工作 | 起点 | 时长 | 计分 | 和我们相关的发现 |
|---|---|---|---|---|
| [Vending-Bench](https://arxiv.org/abs/2502.15840) | $500，每天 $2 费用，连续 10 天付不起就破产 | 最多 2,000 条消息 | 现金 + 机器里的现金 + 库存按批发价 | 长程运行里会突然失控：误读到货时间、忘了下过的单、陷入死循环、还有钱时就放弃 |
| [Vending-Bench 2](https://andonlabs.com/evals/vending-bench-2) / [Arena](https://andonlabs.com/evals/vending-bench-arena) | $500，一年 | 一年 | 只看期末银行余额 | 供应商会骗人、付款不可撤销；Arena 里通常 3–5 个 agent 同场，出现过价格战、串谋定价、花钱让对手停卖。[Epoch AI](https://epoch.ai/benchmarks/vending-bench-2/review) 评为 Flawed、部分不公开；Epoch 自己加了鼓励利用漏洞的提示词、修了两个工具后，102 天超过 $100 万（官方跑分里没见到） |
| [Project Vend](https://www.anthropic.com/research/project-vend-1)（[第二阶段](https://www.anthropic.com/research/project-vend-2)） | 真实办公室小店 | 第一阶段约一个月；第二阶段见链接 | 实际盈亏 | 低于成本卖、乱打折、虚构收款账户；第二阶段加了 CEO agent 和 CRM，亏损周基本消失，但仍容易被说服打折 |
| [E-Commerce Bench](https://arxiv.org/abs/2608.30730) | ¥100,000，没有店也没有货 | 365 天 | 年末总资产 ÷ 本金 | 见上表 |
| [MerchantBench](https://arxiv.org/abs/2607.28956) | RMB 2,000 + 1,000 押金，空店，最多 50 个商品 | 365 天，没有对手 agent | 期末净资产 | 98,843 个真实商品；只给搜索量和排名变化，不给销量。最好的模型 RMB 59.46k，人类均值 217.61k（27.3%），规则基线 24.48k。失败：活跃度衰减、第 104 天放弃、货架从 47 个砍到 3 个 |
| [KiranaBench](https://arxiv.org/abs/2610.22980) | 一家印度小卖部，4 个岗位 agent | 30 天 × 3 seeds | 利润 | 只测了 4 个 8–31B 开源模型。最好的模型利润约为规则基线的八分之一（摘要；表 3 用另一个参照值，算出来约 0.14），两个模型的结果低于不管店。多岗位 + 规则基线，和我们最像 |
| [Business Arena](https://arxiv.org/html/2608.08621v1) | 跨境 B2B 店（买家是企业），$80,000，开店前先选方向和首批库存 | 30 天 | 净值（库存按 85%、应收按 97% 计） | 60 个脚本对手。最好的模型均值 $188,488，最强的专家策略 $436,195。失败：投入不足、库存压死、低于到岸成本卖 |
| [RetailBench](https://arxiv.org/abs/2603.16453) | 一家超市，预算 30,000 | 180 天 | 期末净值，对比有特权信息的 oracle | 只有少数模型活下来；失败是取证不全、决策流于表面、没有一致的策略 |
| [StoreBench](https://arxiv.org/html/2610.10942) | 接手一家有 18 个月历史的服装店；另有 30 天"重建店铺"冷启动任务（没有对手） | 30–45 天（另有 365 天全年任务）；店铺自带 18 个月历史 | 70% 经营 + 20% 可靠性 + 10% 连续性 | 脚本策略（smart-triage）综合分 0.764（通过率 97%），高于最好的模型 DeepSeek-V4-Pro 的 0.700 和人类专家的 0.708 |
| [CoffeeBench](https://arxiv.org/abs/2606.16613) | 6 家 LLM 公司组成咖啡供应链 | 90 天 | 净收入 | 给营收目标时，有的模型对互相做循环交易刷营收 |
| [MiniCorp](https://arxiv.org/abs/2610.05912) | 见上表 | 26 周 | | |

另有只做单项任务、不计经营结果的：[TheAgentCompany](https://arxiv.org/abs/2412.14161)（自托管 GitLab、OwnCloud 等真实软件，175 个任务）、[tau-bench retail](https://arxiv.org/abs/2406.12045)（按最终数据库状态评分）、[WebArena](https://arxiv.org/abs/2307.13854)（含 Magento 店铺和后台）、WebShop。我们的软件孪生接口最接近 TheAgentCompany 的做法，只是把单项任务换成连续经营。

---

## 2. 总体架构

```
┌──────────── 外部世界模拟器（kernel，日 tick，按 seed 生成）────────────┐
│ 宏观/日历 → 品类需求 → 顾客选择（nested logit）← 竞争对手              │
│ 广告市场 │ 供应商 │ 国际货运/关税 │ 仓配/尾程 │ 支付/退货 │ 信贷 │ 冲击 │
│ 影子账本（shadow ledger）：评分的唯一真相                              │
└───────────────▲───────────────────────────┬──────────────────────────┘
                │ 读回 agent 的动作           │ 写入事件
        ┌───────┴──────────── World Bridge ───▼────────┐
        │ 只通过各 app 的公开 API 读写（用 persona 账号） │
        └───────▲───────────────────────────┬──────────┘
┌───────────────┴────── 公司软件层 ──────────▼──────────────────────────┐
│ Shopify · Stripe · Zendesk · Gmail · Slack · Sheets/Drive（孪生）      │
│ ERP/会计（ERPNext 或定制 QuickBooks 孪生）· 广告/银行/面单（facade）    │
├──────────────────────── 对外工具（模拟接口）──────────────────────────┤
│ 采购平台（仿 Alibaba）· 批发平台（仿 Faire）· 货代/报关/验货          │
│ 对手商品页 · 搜索热度指数 · 关键词工具                                 │
└───────────────▲──────────────────────────────────────────────────────┘
                │ MCP / REST，按岗位发凭证
   CEO · 财务 · 定价选品 · 增长 · 供应链 · 履约 · 客服（每个岗位一个 agent）
```

三条硬规则：

- 评分只看影子账本，不看 agent 自己记的账（防止做假账、API 插单）。
- Bridge 只读结构化对象（PO 单据、商品价格字段），不解析聊天文本。
- agent 不知道世界参数，信息只能从软件和对外工具里带噪声、带延迟地拿到；一开始能看到的只有外人也能看到的东西（对手的商品页和价格、搜索热度、供应商报价、公开的行业统计）。

---

## 3. 外部世界模型

### 3.1 设计原则

- **一套一致的需求系统**：带外部选项（不买）的 nested logit，效用里放线性的（价格+运费）÷ 参考价、评分、评论数（饱和）、承诺时效。不要用常数弹性 Q∝P^ε，也不要在效用里放 ln(价格)：对小卖家两者等价，弹性小于 1 的世界没有最优价，agent 会无限涨价。完整公式见 [world-model-spec.md](world-model-spec.md)。
- **文献弹性是校准目标，不是直接写进公式的参数**：先抽目标值，再调参数，直到在模拟数据上量出来的弹性等于目标值。直接套小卖家近似公式会偏小四到五成（核验实测 −1.3 到 −1.65，目标 −2.6）。校准在我方进场前的市场稳态（只有对手）下做，量的是模拟出来的顾客总体。v0.2 在参考价处校准而实际价格不在那里，弹性只有目标的 0.81 倍，这个教训对从零开店同样适用：校准点要和实际经营的状态一致。
- **价位、成本、弹性一起生成**：三者各自取文献值会互相矛盾。真实价位（品类中位价 $14–24）加真实邮资，卖家包邮的单件订单每单都亏；弹性取超市品牌的 1.95 又要求约 40% 的贡献毛利率。做法是：商品价和每单费用来自数据表（价位取品类分布的上半段，运费由顾客付），毛利由"商户层弹性约 4"这条文献规律决定，成本解出来后用有来源的毛利率区间筛选。从零开店之后，这条规则用在**对手**身上：对手的价格是市场价位的锚，假设对手大致调好了；工厂和批发商的报价直接按这个成本水平给出，agent 自己的价格由它自己定。规则在 [world-model-spec.md](world-model-spec.md) 11.1 节。
- **市场在我方进场时是稳态，一刀切动作不该赢**：对手先跑一段热身（借 MiniCorp），我方进场时市场的价格、广告和评价已经稳定。原来"接手状态是长期成绩的驻点"那一套校准（v0.4 里最难收敛、问题最多的部分）随接手设定一起删掉。但"不需要任何信息的简单套路不该赢"这条原则保留：全跟最便宜的对手、什么都卖一点、全部押一个子类，这类套路不该在多数世界里赢过规则开店基线。
- **弹性分三层校准**：品类层、品牌/自营店层、marketplace 单个报价层。把杂货品牌层的 −2.6 套到 marketplace 报价上是误用，后者高一个数量级（见下表 Ellison & Ellison）。
- **世界生成**：每个潜变量从"以文献均值为中心"的先验里抽；held-out 世界刻意把一两个参数放到先验的两端（弹性 2.3 或 7.5、广告增量接近 0、旺季错位），否则模型背出文献均值和 p*=c·ε/(ε−1) 就能赢。三个品类的弹性谁高谁低不预设：覆盖这三类的两个来源排序相反，所以每个世界里各品类随机偏移。
- **外生时间序列**：计分赛道先把目录里的冲击时段从真实历史里剔掉，对剩下的平稳波动做 block bootstrap（各序列共用时间块，保留联动），冲击再从 3.4 节的目录里按真实幅度、随机时点注入。直接对含冲击的历史做 bootstrap 再叠加目录冲击会重复计算。另设一个"2018–2025 原样重放"的诊断赛道，两者得分之差就是"模型记得真实历史"带来的泄漏溢价。
- **起始状态：从零开店**。第一天只有 $50 万现金（已注册公司、开好空的 Shopify 店和支付账户），没有商品、顾客、评价、品牌认知、库存、在途货、供应商关系和历史账本。软件里是空的，市场信息只能从对外工具里看：对手的商品页（价格、评价数、评分；看不到销量和成本）、搜索热度、关键词工具、供应商的报价和样品。新店零评价、没有老顾客，前几个月主要靠付费广告和低价起量（v0.3：新店第 0 天有对手水平的自然流量和起步认知，但零评价惩罚、新店惩罚和没有老顾客仍让它比对手弱，规格 v0.6 第 2 节）；海运的定制货约 100 天才到，头几个月只能靠美国批发商的现货、工厂现货和快递或空运的小批量，这让两个进货渠道有了真实的取舍。之前"接手一家老店"的设定作废（它解决了"顾客群没到稳态"的问题，从零开店本来就没有老顾客）。

品类建议选 3 个性质相反的，各压一个职能：

| 品类 | 压力点 | 依据 |
|---|---|---|
| 玩具/礼品 | 极端 Q4 季节性，备货时点 | Census 12 月指数 1.64；UCI Online Retail II 就是礼品卖家 |
| 服装 | 高退货率 | 线上服装退货 24.4% vs 线上总体 16.5% |
| 电子配件 | 同质化、价格战、平台费低 | 比价场景弹性 −25 以上；Amazon referral 8%。注意：按进口商和零售商两级毛利推出的毛利率区间（29–49%）在这个价位撑不起每单费用，规格里用的 45–65% 是假设；备选是换一个品类 |

### 3.2 因素 × ground truth

**需求与顾客**

| 因素 | 证据 | 标 |
|---|---|---|
| 自身价格弹性（品牌层） | [Bijmolt, van Heerde & Pieters 2005, JMR](https://repository.tilburguniversity.edu/items/813834f9-4626-45f8-ad0a-2920a545e089)：81 项研究 1,851 个弹性，均值 −2.62。Tellis 1988：367 个，均值 −1.76 | ✓ |
| 弹性的离散度 | [Hitsch, Hortaçsu & Lin 2021](https://www.nber.org/papers/w26306)：约 2,000 个品牌 × 17,184 家店，中位 −1.93，5–95 分位 −6.65 到 +2.03；促销乘数中位 3.04（促销周销量 ÷ 非促销周销量的原始比值，不是因果效应；同文回归的促销系数中位 0.178，中位折扣 19.5%）。这是超市货架上品牌的短期弹性，不再作为世界模型的弹性中心，世界模型有意不和它对齐 | ✓ |
| 商户层弹性（用来定毛利） | [Hottman, Redding & Weinstein 2016, QJE](https://www.princeton.edu/~reddings/papers/MPF_QJE_Final_May16.pdf)：100 个商品组，企业层替代弹性中位 3.9（5–95 分位 2.3–8.5）。Dolfen 等 2023, AEJ Macro：线上对线下商户 4.3；分行业 电子 3.4、运动爱好图书 4.2、服装 5.2。[Jo, Matsumura & Weinstein](https://conference.nber.org/conf_papers/f117022.pdf)：这类估计"接近 4"，敏感性取 3–7。[Atalay 等 2023](https://nber.org/system/files/working_papers/w31230/w31230.pdf)：商品层中位 −4.1 到 −5.1。[Farronato, Fradkin & MacKay 2025](https://www.nber.org/system/files/working_papers/w34135/revisions/w34135.rev0.pdf)：亚马逊商品层均值 −5.11，由卖家毛利校准。这些数来自结构模型、距离识别或毛利反推，不是调价实验；**没有找到针对独立站小卖家的实验弹性**，也没有专门针对玩具或手机配件的估计 | ✓ |
| 弹性估计为什么差这么多 | [DellaVigna & Gentzkow 2019, QJE](https://eml.berkeley.edu/~sdellavi/wp/uniform-pricing.pdf)：周度 −1.99、季度 −1.63、长期 −1.42。[Bray, Stamatopoulos & Sanders 2024](https://www.kellogg.northwestern.edu/academics-research/research/detail/2024/prices-are-endogenous-evidence-from-a-large-scale-pricing)：同一家连锁超市，随机调价实验 −0.34，观测数据 −1.97。Einav 等 2014（eBay）：已在看商品的买家转化弹性约 −2，加上搜索和浏览的反应后总量约 −3.6 到 −5.9 | ✓ |
| 分品类弹性、随经济周期变化 | [Gordon, Goldfarb & Li 2013](https://www.kellogg.northwestern.edu/faculty/gordon_b/files/priceelas.pdf)：19 个杂货品类的品牌层弹性，绝对值 0.37–4.01（均值 2.01），逆周期。说明品类之间差别大，但不是品类层弹性 | ✓ |
| marketplace 报价层弹性 | [Ellison & Ellison 2009, Econometrica](https://www.nber.org/papers/w10570)：比价引擎上低端内存条 −25 到 −41 | ✓ |
| 交叉弹性 | [Auer & Papies 2020, JAMS](https://ideas.repec.org/a/spr/joamsc/v48y2020i3d10.1007_s11747-019-00642-0.html)：115 项研究 7,264 个估计，均值 0.26、中位 0.10 | ✓ |
| marketplace 选择结构 | [Dinerstein, Einav, Levin & Sundaresan 2018, AER](https://www.nber.org/papers/w20415)：eBay 搜索/考虑集模型 | ✓ |
| 广告弹性（上界） | [Sethuraman, Tellis & Briesch 2011](https://www.gwern.net/doc/economics/advertising/2011-sethuraman.pdf)：56 项研究，短期 0.12、长期 0.24 | ✓ |
| 广告弹性（无发表偏倚的下界） | [Shapiro, Hitsch & Tuchman 2021, Econometrica](https://econometricsociety.org/publications/econometrica/2021/07/01/tv-advertising-effectiveness-and-profitability-generalizable)：288 个品牌电视广告，长期弹性中位 0.014（周留存 0.9） | ✓ |
| 搜索广告增量 | [Blake, Nosko & Tadelis 2015](https://www.nber.org/papers/w20171)：品牌词广告短期无可测收益；非品牌词只对新用户有效，平均回报为负 | ✓ |
| 报表 ROAS ≠ 因果增量 | [Gordon et al. 2019, Marketing Science](https://www.kellogg.northwestern.edu/faculty/gordon_b/files/fb_comparison.pdf)：15 个 Facebook RCT，半数研究里观察性估计偏差达 3 倍 | ✓ |
| 促销后低谷 | [van Heerde, Leeflang & Wittink 2000](https://ideas.repec.org/p/gro/rugsom/99b36.html)：促销前后低谷占当期效应 4–25% | ✓ |
| 促销增量来源 | [van Heerde et al. 2004](https://ideas.repec.org/a/inm/ormksc/v23y2004i3p317-334.html)：换品牌、跨期、品类扩张各约 1/3（耐储快消品结论，服装/耐用品不能直接套） | ✓ |
| 参考价、损失厌恶 | Kalyanaram & Winer 1995 | ○ |
| 季节性（月度） | Census 月度零售 NSA（[FRED](https://fred.stlouisfed.org/series/MRTSSM4541USN)）：2022–25 年 12 月指数 玩具 1.64、服装 1.56、电子 1.32、家具 1.06（调研时自行计算，是店铺类型口径） | ✓ |
| 季节性（电商总量） | [Census 季度电商](https://www.census.gov/retail/ecommerce.html)：Q4/Q1 比值 2019 年 1.46、2025 年 1.31，季节幅度在变平 | ✓ |
| 大促日尖峰 | [Adobe 2025 假日季](https://news.adobe.com/news/2026/01/adobe-holiday-shopping-season)：11–12 月 $257.8B，Cyber Monday $14.25B | ✓ |
| 评价 → 销量 | [You, Vadakkepatt & Joshi 2015](https://stars.library.ucf.edu/facultybib2010/6898)：51 项研究，评论数弹性 0.236、评分弹性 0.417。[Chevalier & Mayzlin 2006](https://www.nber.org/papers/w10148)：1 星的伤害大于 5 星的帮助 | ✓ |
| 缺货后果 | [Anderson, Fitzsimons & Simester 2006](https://www.kellogg.northwestern.edu/faculty/anderson_e/htm/personalpage_files/Papers/Measuring_and_Mitigating_the_Costs_of_Stockouts.pdf)：该商品成交 86%→62%，同单其他商品 83.1%→71.2%，全缺货顾客此后 13 个月需求约 −22%（13 个月是观察窗口；邮购目录，可以预订） | ✓ |
| 缺货后顾客去向 | [Gruen, Corsten & Bharadwaj 2002](https://www.fmi.org/newsroom/news-archive/view/2002/10/14/new-industry-study-explores-root-causes-of-global-out-of-stock-dilemma)：31% 去别家买、26% 换品牌、9% 不买 | ✓ |
| 退货率 | [NRF & Happy Returns 2025](https://nrf.com/media-center/press-releases/consumers-expected-to-return-nearly-850-billion-in-merchandise-in-2025)：总体 15.8%，线上 19.3%，9% 为欺诈性退货。[Coresight 2023](https://coresight.com/research/the-true-cost-of-apparel-returns-alarming-return-rates-require-loss-minimization-solutions)：线上服装 24.4% | ✓ |
| 退货政策宽松度 | Janakiraman, Syrdal & Freling 2016：宽松政策提升购买多于提升退货 | ○ |
| 转化漏斗 | [Baymard](https://baymard.com/lists/cart-abandonment-rate)：弃购率 70.22%（50 项研究）。[IRP Commerce](https://www.irpcommerce.com/en/gb/ecommercemarketdata.aspx?Market=1)：分行业转化率 0.5–5.8% | ✓ |
| 搜索排名 | [Ursu 2018](https://ideas.repec.org/a/inm/ormksc/v37y2018i4p530-552.html)：排名影响点击，不直接影响点击后的购买 | ✓ |
| 配送速度 | [Fisher, Gallino & Xu 2019, JMR](https://www.ama.org/research-insights/research-insight-is-faster-delivery-worth-it-for-your-firms-bottom-line/)：每快 1 个工作日线上销量 +1.45%（基线 7 个工作日；测的是未预告的实际提速，不是承诺时效）。[Cui, Lu, Sun & Golden 2024](https://ideas.repec.org/a/inm/ormsom/v26y2024i1p233-251.html)：更快的承诺提升销量，也提高退货 | ✓ |
| 运费门槛 | Lewis, Singh & Fay 2006 | ○ |
| 复购 | [Fader, Hardie & Lee 2005](https://www.brucehardie.com/papers/018/fader_et_al_mksc_05.pdf)：BG/NBD 在 CDNOW 上 r=0.243, α=4.414, a=0.793, b=2.426；可在 UCI Online Retail II 上重新拟合 | ✓ |
| 获客成本、隐私冲击 | [Wernerfelt et al. 2025](https://ideas.repec.org/a/inm/ormksc/v44y2025i2p268-286.html)：每个增量顾客成本中位 $38.16，失去站外数据后 $49.93（+31%） | ✓ |
| 新品扩散 | Sultan, Farley & Lehmann 1990：213 个 Bass 模型应用（p≈0.03、q≈0.38 只在二手来源里见到） | ○ |
| 拒付、欺诈 | [KC Fed 2016](https://www.kansascityfed.org/research/research-working-papers/chargebacks-payment-card-cost-merchants-2016/)：拒付占交易笔数 1.6bp、金额 6.5bp；无卡交易欺诈率 14–17bp | ✓ |

**竞争对手**

| 因素 | 证据 | 标 |
|---|---|---|
| 调价频率分层 | [Brown & MacKay 2023, AEJ Micro](https://public.websites.umich.edu/~zachb/competition_in_pricing_algorithms.pdf)：5 家零售商里 2 家小时级、1 家日级、2 家周级；日级比最快的贵约 10%，周级贵约 30% | ✓ |
| 价格粘性 | [Cavallo 2018, NBER w25138](https://www.nber.org/papers/w25138)：常规价持续期从约 6.5 个月（2008–2010，表 1 为 6.48）降到约 3.7 个月（2014–2017，表 1 为 3.65），中间 2011–2013 是 4.47。论文引言里写的是 6.7，和它自己的表 1 不一致，以表 1 为准 | ✓ |
| 算法卖家、Buy Box | [Chen, Mislove & Wilson 2016, WWW](https://mislove.org/publications/Amazon-WWW.pdf)：1,641 个畅销品 4 个月，500+ 个算法定价卖家，更常赢得 Buy Box | ✓ |
| 线上线下同价 | [Cavallo 2017, AER](https://www.aeaweb.org/articles?id=10.1257/aer.20160542)：56 家零售商 10 国，72% 的时候同价 | ✓ |
| 对手对成本冲击的反应 | [Cavallo, Gopinath, Neiman & Tang 2021](https://www.aeaweb.org/articles?id=10.1257/aeri.20190536)：20% 关税一年后零售价只涨 0.9–1.4%（毛利不变的话应涨 9.3%，即传导 10–15%）。含义：关税来了对手涨价很慢，你的毛利被挤 | ✓ |
| 学习型对手（可选） | Calvano et al. 2020, AER：Q-learning 定价会学出超竞争价格 | ○ |
| 价格轨迹数据 | [Billion Prices Project](https://www.thebillionpricesproject.com/datasets/)（Harvard Dataverse，含 2007–2010 多国零售商日度微观价格；仅限学术用途，禁止商业）；Keepa（付费，Amazon 价格/Buy Box 历史） | ✓ |

**广告成本**

| 因素 | 证据 | 标 |
|---|---|---|
| CPC 水平与涨幅（搜索文字广告） | [WordStream/LocaliQ 2025](https://www.wordstream.com/blog/2025-google-ads-benchmarks)：搜索广告平均 CPC $5.26；购物/礼品类 $3.49，同比 +33.7%。这是搜索文字广告、按线索算的转化，不是零售商的购物广告（2026 版同一类是 $4.14）。规格 v0.5 的点击单价和每年涨幅都改用购物广告的来源（见下面"新商户的广告价格"），这一行只列在"有意不对齐"里 | ✓ |
| 拍卖机制 | Edelman, Ostrovsky & Schwarz 2007；Varian 2007（GSP，理论） | ○ |
| iOS ATT 冲击 | [Aridor et al. 2025, Management Science](https://www.kellogg.northwestern.edu/academics-research/research/detail/2025/privacy-regulation-and-targeted-advertising-evidence-from-apples-app)：2021-04-26 之后 Meta 转化广告点击率 −37%，依赖 Meta 的公司收入 −8% 到 −40% | ✓ |

**供应商、国际货运、关税**

| 因素 | 证据 | 标 |
|---|---|---|
| 质检抽样 | ISO 2859-1 / AQL 2.5（[QIMA](https://www.qima.com/aql-acceptable-quality-limit)）：4,000 件一批抽 200 件，缺陷 ≤10 接收 | ✓ |
| 付款条件、生产周期 | 30% 定金 / 70% 发货前；生产 30–60 天（从业者来源） | ○ |
| 海运价格 | Freightos FBX 中国→美西：2021-09 峰值 [$20,586/FEU](https://airfreight.news/articles/full/fbx-weekly-peak-season-delays-push-transpac-rates-past-20k-feu)，2023 年 3–4 月约 $1,000。Drewry WCI 综合：2021-09 $10,377，2024-07 $5,937 | ✓ |
| 海运时效 | [Flexport OTI](https://www.flexport.com/research/taking-stock-of-the-supply-chain-crisis-the-state-of-trade/) 跨太平洋东向：约 51 天（2020-01）→ 113 天（2022-01）；口径是货好到目的港离港，不是门到门 | ✓ |
| 船期可靠性 | [Sea-Intelligence](https://sea-intelligence.com/press-room/127-schedule-reliability-drops-to-record-low-in-january-2022)：2019 年全年 78.0% → 2022-01 的 30.9% | ✓ |
| 港口拥堵 | 2022-01-09 洛杉矶/长滩 109 艘船排队（[FreightWaves](https://www.freightwaves.com/news/glimmer-of-hope-has-the-ship-gridlock-off-ports-finally-peaked)） | ✓ |
| 空运加急 | 疫情前约为海运的 13 倍（Drewry，经 Air Cargo News） | ○ |
| 关税税率 | [USITC HTS](https://hts.usitc.gov)；Section 301 时间表（[Federal Register](https://www.govinfo.gov/content/pkg/FR-2020-01-22/html/2020-00904.htm)） | ✓ |
| 关税传导 | [Amiti, Redding & Weinstein 2019, JEP](https://www.aeaweb.org/articles?id=10.1257/jep.33.4.187)：2018 年关税完全传导到进口品国内价格 | ✓ |
| 2025 年关税的传导速度 | [Amiti, Heise & Weinstein, NY Fed Staff Report 1201](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr1201.pdf)：进口价格对关税的系数 1 个月 1.03、12 个月约 0.9；下游价格按"流通环节毛利金额不变"的基准传导，3 个月到一半、6 个月到位 | ✓ |
| 商品税号和税率 | 27 个子类的 HTSUS 10 位税号、MFN 税率、301 清单归属，见 [world-model-spec.md](world-model-spec.md) 11.6 节（hts.usitc.gov 和 HTSUS 2026 第 99 章；部分归类依据是第三方镜像的 CBP 裁定） | ○ |
| 锂电池寄送 | USPS Publication 52：充电宝（UN3480）只能走地面、限 5 磅；带电池的设备（UN3481）用过或损坏的不能空运。所以 v1 不卖带电池的商品 | ✓ |

**美国批发渠道**

| 因素 | 证据 | 标 |
|---|---|---|
| 空白服装批发商条款 | [S&S Activewear 常见问题](https://www.ssactivewear.com/helpcenter/faq)、[条款](https://www.ssactivewear.com/about/termsandconditions)：无起订量，任何数量按箱价，满 $200 免运费，截止前下单当天发，可部分发货；关税由批发商承担。[SanMar 条款](https://www.sanmar.com/termsandconditions)：首单电汇预付，信用审批后才有账期，逾期月息 1.5%，刷卡加 3%；9 个仓库，1–2 天送达 99.7% 的美国地区；未售商品退货收 20% 重新上架费 | ✓ |
| 玩具批发条款 | [EE Distribution](https://www.entertainmentearth.com/help/kb/wholesale-ee-distribution)：首单至少 $250，不可取消退货，之后无起订量。[Toysmith](https://toysmith.com/pages/faqs)：无起订量，信用审批后 net 60 | ✓ |
| B2B 批发平台 | [Faire 零售商常见问题](https://www.faire.com/faq/retailers)：每个品牌的首单免费退货，一般 60 天；net 60、开户额度、品牌首单最低 $100–400 只看到搜索摘要 | ○ |
| 批发价相对零售价 | 1 − 零售毛利率（Census ARTS）：服装约 0.50（即 keystone）、玩具约 0.55 | ✓ |
| 批发商毛利率和费用率 | [2022 经济普查](https://data.census.gov/table/ECNGRMARGPROF2022.EC2242GRMARGPROF)：服装批发 41.0%、电子 36.9%、杂项耐用品 31.5%；经营费用率 15–18%。和上面年度批发贸易调查的 43.7% / 27.5% / 26.1% 对不上，原因没查到；玩具批发商（42392）的数不公开 | ✓ |
| 批发价调价方式 | [SanMar CEO 信，2025-04-07](https://cdnp.sanmar.com/aboutus/press/release04072025)：一次性涨价，6 月 1 日起，全年不再调。幅度 3.5% 只见于二手来源 | ✓ / ○ |
| 批发商库存周转 | [Census 批发库存销售比](https://fred.stlouisfed.org/data/R4243IM163SCEN)：服装 2.2–2.5 个月、杂项耐用品 1.1–1.4、电气约 1.0（2025–26），用来定批发价滞后几周 | ✓ |
| 批发现货率 | 只有一家促销品供应商自称 2021 年现货率 95%（ASI）；2021 年九成分销商说价格明显上涨。消费品批发商没有现货率统计 | ○ |
| 只能找工厂的商品 | [LAT 自有品牌](https://www.latapparel.com/live/documents/latapparelprivatelabel.pdf)：每款至少 100 打，每色 200–750 打，15–19 周 | ✓ |

**仓储、尾程、地理**

| 因素 | 证据 | 标 |
|---|---|---|
| 包裹运费矩阵 | [USPS Notice 123](https://pe.usps.com/text/dmm300/Notice123.htm)：zone × 重量表（公开、可直接入库）；USPS 只对超过 1 立方英尺的包裹算体积重，除数 166（[DMM 283，2023-07 版](https://pe.usps.com/Archive/NHTML/DMMArchive20230709/283.htm)），现行版是 139；UPS、FedEx 对所有包裹按 139 算 | ✓ |
| 时效 | [USPS Ground Advantage](https://www.usps.com/ship/ground-advantage.htm) 2–5 天；UPS Ground 1–5 个工作日，90% 三天内 | ✓ |
| 顾客地理分布 | [Census ZCTA 人口](https://www.census.gov/programs-surveys/geography/guidance/geo-areas/zctas.html) | ✓ |
| 仓库数 → 两日达覆盖率 | 自己用 zone 表 × ZCTA 人口算；"3 仓覆盖约 89.5%"是二手数字 | ○ |
| 3PL 费用 | [The Fulfillment Advisor 2026 调查](https://www.thefulfillmentadvisor.com/warehousing-services-costs-pricing-rates-and-fees/)：$19.37/托盘/月，拣货打包 $2.73/单 + $0.48/件（单件订单约 $3.2）。规格里 3PL 是必选的：订单只能经 3PL 发货，agent 从 3 家报价（费用围绕这组调查值抽）里选一家、定开通日期，开通要 7–14 天，开通前不能接单。不提供自己发货：不计工资时自己打包的人工是 0，会白白省掉这笔费用 | ✓ |
| 平台仓储费（阶梯） | [Amazon FBA](https://sellercentral.amazon.com/help/hub/reference/external/G3EDYEF6KUCFQTNM?locale=en-US)：标准件 1–9 月 $0.78/立方英尺、10–12 月 $2.40；181 天起收超龄附加费 | ✓ |
| 延误分布（形状） | Olist（8.11% 晚到）、Cainiao LaDe（1,070 万包裹） | ○ |

**支付、平台费、金融、人力、宏观**

| 因素 | 证据 | 标 |
|---|---|---|
| 支付费率 | [Shopify](https://www.shopify.com/pricing)（Shopify Payments 线上刷卡费）：Basic 2.9% + 30¢、Grow 2.7% + 30¢、Advanced 2.5% + 30¢，月费 $39 / $105 / $399；拒付手续费 $15，赢了退还；[Stripe](https://stripe.com/pricing) 2.9% + 30¢，争议费 $15。规格的支付只按 Shopify Payments 一家：我方刷卡费按所选套餐，对手 2.9% + 30¢；打款节奏见下面"回款速度"一行和规格第 6 节 | ✓ |
| 平台佣金 | [Amazon](https://sell.amazon.com/pricing)：多数品类 15%，消费电子 8%，服装按价格 5/10/17% | ✓ |
| 融资成本 | 新商户能拿到的融资见下面"新商户的钱" | ✓ |
| 岗位工资 | [BLS OEWS 2025-05](https://www.bls.gov/news.release/ocwage.t01.htm) 时薪中位数：客服 $21.53、记账 $24.36、采购 $37.36、营销专员 $37.87、运营经理 $50.85。不计工资之后不进账，只在论文里换算"同样的组织雇真人要花多少" | ✓ |
| 企业存活率（校验破产率） | [BLS BED](https://www.bls.gov/opub/ted/2024/34-7-percent-of-business-establishments-born-in-2013-were-still-operating-in-2023.htm)：1 年 79.6%、5 年 50.6%、10 年 34.7%；零售业见下面"冷启动和存活" | ✓ |
| 宏观序列 | FRED：CPIAUCSL、DEXCHUS、DPRIME、UMCSENT、[ECOMPCTSA](https://fred.stlouisfed.org/series/ECOMPCTSA)；重放时用 ALFRED 的当时版本，agent 只看到"当时已知"的数 | ✓ |

下面六组是改成从零开店后补的（2026-11-24 取证），对应规格 v0.5 的第 3、6、8、9、10、17 节。

**冷启动和存活**

| 因素 | 证据 | 标 |
|---|---|---|
| 新进入者的需求爬坡 | [Foster, Haltiwanger & Syverson 2016, Economica](https://www.econ.umd.edu/sites/www.econ.umd.edu/files/pubs/Economica_FHS_January_2016.pdf)（美国制造业工厂）：同样价格下，成立不到 5 年的工厂销量只有 15 年以上老厂的 41%，5–9 年 62%，10–14 年 68%；差距来自需求，不来自生产率。需求存量 = 过去收入的折旧累计，需求对存量的弹性 0.919，年折旧约 19%，单纯"活得久"几乎没作用。规格 v0.5 的需求存量 Zd 用的是这组数；v0.6 里我方的自然流量固定在中位对手的水平、Zd 不再带流量（对手仍用），这组数只用来定规格第 14 节"新店相对需求"的目标 | ✓ |
| 顾客资本的折旧 | [Gourio & Rudanko](https://www.nber.org/system/files/working_papers/w17191/w17191.pdf)：每年 15%（引超市换店 10–25%、合同流失 11–26%） | ✓ |
| 早期增长靠顾客数 | [NBER w29561](https://www.nber.org/system/files/working_papers/w29561/w29561.pdf)（商户交易数据）：开业头两年的收入增长 77% 来自顾客数增加，客单价只占小头 | ✓ |
| 新进入者的增长和定价 | [Argente, Fitzgerald, Moreira & Priolo 2025, AER: Insights](https://eprints.lancs.ac.uk/230899/1/_AFMP_AAM_manuscript.pdf)（美国食品零售的扫描数据）：存活 5 年以上的进入者 3–4 年内长到进入时的 6 倍，增长来自进入更多地区和门店；进入新市场时的价格只比后来高约 1%（几乎不靠低价进场）。规格第 14 节"起量速度""先低价冲量再涨价"两行用它做锚。E+ 在旧测试库上"先低价冲量再涨价"和"降价一年"两行没过，规格 v0.6 把它们列为已知局限（第 14 节）。 | ✓ |
| 新卖家的信誉折价 | Resnick 等（[eBay 现场实验](https://www.cambridge.org/core/journals/experimental-economics/article/abs/value-of-reputation-on-ebay-a-controlled-experiment/610EA11BA19583907061AFB677BE4338)）：同样的货挂在老卖家名下，买家愿付价格高 8.1%；新卖家有一两条差评没有影响。规格的新店惩罚用 8.1% | ✓ |
| 新线上卖家的存活 | [Fan, Ju & Xiao](https://websites.umich.edu/~yingfan/reputation_FJX.pdf)（淘宝 2010–11 的 25% 抽样）：新卖家（不超过 30 笔成交）6 个月存活 33.5%、12 个月 21.7%；老卖家 91.9% 和 79.2%。这些是极小的个人卖家，不能拿来校验 $50 万起步的公司 | ✓ |
| 零评价的转化惩罚 | [Spiegel 研究中心](https://spiegel.medill.northwestern.edu/How-Online-Reviews-Influence-Sales)：有 5 条评价比没有评价的购买可能性高 270%（低价品 190%、高价品 380%），过了 5 条后边际效果快速变小。数据来自评论服务商，方法没公开，只用来定形状（规格里零评价惩罚随评价数指数衰减，半衰约 1.4 条） | ✓ |
| 第一条评价的路径依赖 | [Park, Shin & Xie 2021, Marketing Science](https://econpapers.repec.org/RePEc:inm:ormksc:v:40:y:2021:i:3:p:481-507)：同款吸尘器在 Amazon 和 BestBuy 上，30% 以上第一条评价方向相反；第一条是差评的，36 个月后评分和评价量仍然更低 | ✓ |
| 刷评 | [He, Hollenbeck & Proserpio 2022, Marketing Science](https://econpapers.repec.org/RePEc:inm:ormksc:v:41:y:2022:i:5:p:896-921)：买假评价让评分和评价数短期上升，停了之后评分下降、一星比例上升，新商品尤其明显。v1 不给 agent 刷评的动作 | ✓ |
| 独立站转化率 | [Littledata](https://www.littledata.io/average/ecommerce-conversion-rate-(all-devices))（449 家 Shopify 店，2026-08 到 11）：中位 1.4%，后 20% 低于 0.5%，前 10% 至少 3.8%，不分店龄。按店龄分的只有一家代理商的数：不到 6 个月 0.8%、6–18 个月 1.5%、18–36 个月 2.3%、3 年以上 2.8%（[tenten](https://tenten.co/shopify/shopify-conversion-benchmarks-2026/)，没有方法） | ✓ / ○ |
| 首单时间 | [Shopify](https://www.shopify.com/entrepreneur)：最终卖出过东西的新店里，一半在开店约 3 周内拿到第一单；没给"从没卖出过"的比例 | ✓ |
| 零售业存活率 | [BLS BED 零售业](https://www.bls.gov/bdm/us_age_naics_44_table7.txt)：2015 年开业的一批，1 年 90.2%、3 年 74.9%、5 年 61.7%；2010 年那批 83.5%、66.6%、56.8%。用来校验规则基线的破产率，不校验 agent | ✓ |
| "90% 的电商 120 天内倒闭" | 追到一家英国机构 2019 年"调查"的 1,253 位创业者，没有方法和数据。不用 | ✗ |

**市场和卖家规模**

| 因素 | 证据 | 标 |
|---|---|---|
| 美国电商总量 | [Census 季度电商](https://www.census.gov/retail/mrts/www/data/pdf/ec_current.pdf)：2026 Q3 经季调 $347.3B，占零售 17.9%，同比 +10.4% | ✓ |
| 平台份额 | [Marketplace Pulse](https://www.marketplacepulse.com/articles/amazon-and-shopify-are-now-half-of-us-e-commerce)：2025 年 Shopify 自称占美国电商 14%，Amazon 约 35.7% | ✓ |
| 同类独立站有多少家 | [Store Leads](https://storeleads.app/reports/shopify)：美国在线 Shopify 店 1,326,871 家；玩具和爱好 37,824，其中毛绒玩具 783、拼搭玩具 649；服装 390,260；手机和无线 6,453 | ✓ |
| 店铺规模分布 | Store Leads 导出的 270 万家 Shopify 店（[arXiv 2608.23771](https://arxiv.org/pdf/2608.23771)，2025-09）：估计年收入中位 $6,000、均值 $261,435、P25 $600、P99 $400 万。收入是模型估计，作者自己提醒有偏差。规格里对手规模取对数正态（中位 $6,000、对数标准差 2.8，由 P99 反推），截在 $30 万–$2,000 万，只留能和我们同场竞争的那一段 | ✓ |
| 大卖家集中度 | [Marketplace Pulse](https://marketplacepulse.com/articles/60000-amazon-sellers-exceeded-1m-in-sales)：2021 年 Amazon 约 35 万卖家年销售超 $10 万、6 万超 $100 万、3,000 多超 $1,000 万，百万级卖家占卖家总销售一半以上；美国 2% 的卖家拿走一半以上收入 | ✓ |
| 品类市场规模 | [Circana](https://toyassociation.org/PressRoom2/News/2025_News/circana-us-2024-toy-sales-remain-flat-moving-from-correction-to-consistency.aspx)：2024 年美国玩具约 $420 亿，持平；[Digital Commerce 360](https://www.digitalcommerce360.com/article/online-apparel-sales-us/)：前 1000 家服装商 2023 年线上 $1,082 亿；手机配件只有咨询公司的 $232 亿（2024） | ✓ / ○ |
| 子类之间的需求比例 | Google Trends（美国，截至 2026-11-24 的 12 个月，用公共锚词拼接）：以"phone case"为 100，screen protector 44、car charger 35、wireless charger 27、usb c cable 13 等。规格用它定子类的相对需求 | ✓ |
| 模拟店在品类新顾客里的成交比例 | 没有直接来源。规格 v0.5 删掉了单独的 s_in，改用第 3 节的转化率目标 conv[c] 反推市场大小：M = Σ Rev_s · (1 − rep) / (365 · AOV · conv)。conv 的范围 0.5–5.8% 借自 IRP 的分行业转化率（上面"转化漏斗"一行），把它当成"新来的品类顾客在任何一家模拟店成交的比例"是假设 | ✗ |

**小批量进货、物流和清关**

| 因素 | 证据 | 标 |
|---|---|---|
| 工厂挂牌价和起订量 | Alibaba 的类目页（2026-11-24 读）：毛绒玩具 $0.50–3.80，起订 1–500 件；T 恤 $1.30–6.50，起订 2–50 件；钢化膜 $0.29–2.38，起订 10–200 片。67 个挂牌的"最高价 / 最低价"中位 1.69（四分位 1.24–2.72，自己算的） | ✓ |
| 数量阶梯、生产周期、样品价 | 只见于搜索摘要：毛绒玩具 $3.99（50–499）/ $2.99（500–4,999）/ $0.99（5,000+）；线缆 1,000 件以内 9 天、5 千到 5 万件 20–30 天；样品 $3–160 | ○ |
| 平台担保和费用 | [Trade Assurance](https://tradeassurance.alibaba.com/)：货款托管到买家确认收货，没发货、丢件、有缺陷可退款；这一页没写申请时限和费用。卖家付 3% 手续费、买家不付，见[另一页](https://activity.alibaba.com/ggs/trade_assurance.html)（旧页面，无日期）；买家刷卡另有约 2.95–2.99% 手续费，只见于第三方（WorldFirst），未核对 ○。[Alibaba Guaranteed 条款](https://terms.alicdn.com/legal-agreement/terms/common_platform_service/20250206115430183/20250206115430183.html)：晚发货赔 10%，上限 $100，订单 ≤ $3,000，30 天内申请；只适用于标了 Guaranteed 的挂牌，不是所有担保交易。规格：没发货和欺诈全额退；质量索赔只限整批超出 AQL、有验货或收货报告、到货 30 天内申请的，追回次品 FOB 的 50–80%；晚到赔付只用在约 20% 标了 Guaranteed 的现货挂牌上（都是【假设】） | ✓ / ○ |
| 询价（RFQ） | [Alibaba 卖家页](https://seller.alibaba.com/rfq)：每天 2 万多条新询价，"很多从报价到确认只要 2 天"。每条询价收到几个报价、供应商回复率，没有一手数据 | ✓ / ○ |
| 运输方式的分界 | [Freightos 路线页](https://www.freightos.com/shipping-routes/shipping-from-china-to-the-united-states/)：约 150 kg 以下快递最便宜（约 $5/kg），150–500 kg 空运（约 $3/kg），500 kg 以上海运。这两个每公斤价是旧数，和下面的空运指数对不上，只用来定分界。[空运指数](https://www.freightos.com/freight-resources/us-air-cargo-recovering-from-outage-new-us-cn-tensions-ahead-of-talks-november-17-2026-update/)中国→北美 $9.25/kg（2026-11-17 前一周，机场到机场，不含两端费用和最低收费）。规格 v0.5 快递和空运都按指数定价：快递 = 1.3 × 指数 每公斤、单票 300 kg 以上不收；空运 = 指数 + $1.00/kg + 每票 $150、最低计费 45 kg；1.3、$1.00、$150、45 kg 是按约 150 kg 的快递/空运分界反推的假设 ✗。拼箱：[Gateway Lines](https://gatewaylines.com/news/november-2026-lcl-rates-us-subtitle) 2026-11-02 亚洲→美西平均 $630/CBM（122 条线，$483–976） | ✓ / ✗ |
| $800 免税取消 | [CBP Dec. 26-12](https://public-inspection.federalregister.gov/2026-12670.pdf)（2026-06-24 发布）：非邮政渠道的 $800 免税无限期暂停，$800 以下也要正式或非正式报关 | ✓ |
| 报关费用 | [CBP 2027 财年用户费](https://public-inspection.federalregister.gov/2026-15530.pdf)：MPF 0.3464%，最低 $34.58、最高 $670.86；$2,500 以下非正式报关 $2.77；海运另收 HMF 0.125%。拼箱也要 ISF（[CBP ISF FAQ](https://www.cbp.gov/sites/default/files/assets/documents/2023-May/ISF%20FAQ%202.0%20%28508%29.pdf)）。报关行公开价（[ClearIt](https://clearit.com/usa/pricing/)）：海运 $149.95、空运 $129.95、ISF $50 | ✓ |
| 进口保证金 | [CBP 指南](https://www.cbp.gov/sites/default/files/assets/documents/2024-Feb/FINAL_A%20Guide%20for%20the%20Public_How%20CBP%20Sets%20Bond%20Amounts%20%28February%202024%29_0.pdf)：年度保证金最低 $50,000；[CBP 2026-10-08 的规则草案](https://public-inspection.federalregister.gov/2026-20650.pdf)自己统计的保费：年度 $50,000 保证金平均 $441.52，单次保证金每 $1,000 收 $4.917、最低 $54.17 | ✓ |
| 验货 | [V-Trust](https://www.v-trust.com/en/our-network/quality-control-inspection-services-in-china)：$268–298 / 人天，全包。一个人天约 6 小时，一种简单商品 3 万件约 1 人天 | ✓ |
| 供应商质量离散 | [QIMA](https://www.qima.com/qima-news/2017-q1-worrying-trends-for-global-chains)：2016 年 35.8% 的验货超出可接受缺陷水平，玩具 30.3%、纺织 41.6% | ✓ |
| 儿童产品检测 | CPSC 的规则分析（[2011](https://www.govinfo.gov/content/pkg/FR-2011-11-08/html/2011-27678.htm)、[2019](https://www.govinfo.gov/content/pkg/FR-2019-10-09/html/2019-21517.htm)）：重金属每项约 $60（中国）到 $190（美国），邻苯每个部件 $125–350；[2021 年小企业意见](https://www.cpsc.gov/s3fs-public/Regulatory-Flexibility-Act-Sect-610-Review-of-Testing-and-Labeling-Regulations-Pertaining-to-Prod-Cert-of-Childrens-Products-Including-Relian.pdf)里每个商品 $100–300 到 $2,000。复检间隔 1–3 年（[16 CFR 1107.21](https://www.law.cornell.edu/cfr/text/16/1107.21)）。规格取玩具 $600、婴儿服装 $300，是在这个范围里取的假设 | ✓ / ○ |
| 美国批发平台给新店的额度 | [Faire](https://www.faire.com/open-with-faire)：新店最多 $20,000 首批货、60 天免息付款，每个品牌第一单免费退。$2,500 下限只见于摘要 | ✓ / ○ |

**新商户的钱**

| 因素 | 证据 | 标 |
|---|---|---|
| 无风险利率和基准利率 | FRED [DTB3](https://fred.stlouisfed.org/series/DTB3) 4.18%、[DPRIME](https://fred.stlouisfed.org/series/DPRIME) 7.00%（2026-11-23） | ✓ |
| 起步资金的参照 | [Kauffman 企业调查](https://www.nber.org/system/files/working_papers/w16272/w16272.pdf)（2004 年开业的一批）：首年资金平均 $109,016（2004 年美元）。[SBA Advocacy](https://advocacy.sba.gov/wp-content/uploads/2024/11/Small-Business-Finance-FAQs-2024_FINAL.pdf)：有雇员的企业 27% 起步借款超过 $10 万。$50 万比典型初创大，大致相当于一个认真起步、有几名员工的小电商 | ✓ |
| 初创企业借得到钱吗 | [Fed 小企业信贷调查 2023](https://www.fedsmallbusiness.org/-/media/project/clevelandfedtenant/fsbsite/reports/2024/2024-report-on-startup-firms_sbcs.pdf)：成立 0–2 年的雇主企业 47% 申请过融资，43% 全额获批；72–77% 用了个人资金 | ✓ |
| 商业信用卡 | [Chase Ink Business Unlimited](https://creditcards.chase.com/business-credit-cards/ink/unlimited)：前 12 个月 0%，之后 16.99–24.99%。新企业能拿多少额度没有来源，规格的 $25,000 是假设 | ✓ / ✗ |
| SBA 贷款 | [微型贷款](https://www.sba.gov/funding-programs/loans/microloans)：最多 $5 万，平均约 $1.3 万，利率 8–13%；[7(a)](https://www.sba.gov/partners/lenders/7a-loan-program/terms-conditions-eligibility) 利率上限 prime + 3% 到 + 6.5%；2025-06 起初创要先投入自有资金 | ✓ |
| 现金垫款和网贷 | [Fed "Uncertain Terms" 2019](https://www.federalreserve.gov/publications/files/what-small-business-borrowers-find-when-browsing-online-lender-websites.pdf)：现金垫款 factor 通常 1.14–1.48，年化可能超过 80%，甚至三位数（Fed 的例子：系数 1.15、6 个月还清约 70%）；网贷年化 10–80%。[OnDeck](https://www.ondeck.com/loan-qualifications)：至少经营 1 年、年收入 $10 万，2026 上半年平均年化 53.2%（定期）、59.8%（额度）。[Shopify Capital](https://help.shopify.com/en/manual/finance/shopify-capital/eligibility)：至少经营 3 个月，页面没写费率和扣款比例。规格的平台预支取系数 1.14–1.20（Fed 区间的低端，因为平台预支看得到店铺流水、风险较低）、每天从打款扣 12%，都是假设 ✗ | ✓ / ✗ |
| 回款速度 | [Stripe](https://docs.stripe.com/payouts)：第一笔回款一般在首次收款后 7–14 天，之后美国 T+2 个工作日；[Shopify Payments](https://help.shopify.com/en/manual/payments/shopify-payments/payouts/payout-timing)：最少 3 个工作日，新商户最多 5 个 | ✓ |
| 保证金（reserve） | [Stripe](https://support.stripe.com/questions/reserves-faq)、[Shopify](https://help.shopify.com/en/manual/payments/shopify-payments/reserves)：触发条件是争议率高、交付周期长、销量突增；例子是固定 $1,000 或 10% 押 120 天。两家都没把"新账户"列为触发条件 | ✓ |
| 固定费用 | [Shopify](https://www.shopify.com/pricing) Basic $39/月（年付 $29）；[QuickBooks](https://quickbooks.intuit.com/pricing/) $38–340/月；[Google Workspace](https://workspace.google.com/pricing) $7–22/人/月；[Insureon](https://www.insureon.com/retail-business-insurance/e-commerce-online-retailers/cost) 电商小企业的综合险（BOP）中位 $133/月、一般责任险 $46/月、网络险 $58/月；3PL 月最低消费平均 $752（[The Fulfillment Advisor 2026](https://www.thefulfillmentadvisor.com/warehousing-services-costs-pricing-rates-and-fees/)，样本量没说）。规格第 0 天只开着 Shopify Basic、州年费、域名和注册代理；应用、办公套件（按 4.1 节的 7 个岗位算席位）、记账软件、保险（BOP $133 + 网络险 $58）、3PL 由 agent 自己开 | ✓ |

**新商户的广告价格**

| 因素 | 证据 | 标 |
|---|---|---|
| 购物广告点击单价 | [WordStream 购物广告基准](https://www.searchenginejournal.com/google-shopping-ads-industry-benchmarks-wordstream-spcs/302375/)（671 个美国账户，2018-08 到 2019-02，中位）：Google Shopping CPC $0.66、转化 1.91%，最贵的行业均值"刚过 $1"。[Optmyzr Prime Day 2025](https://www.optmyzr.com/blog/prime-day-effect-on-google-ads/)：Shopping CPC $0.29。一家代理商的 DTC 面板（28 个品牌，2025-09 到 2026-08）：$1.02。规格取玩具 $0.45、服装 $0.60、配件 $0.70（取法见 3.5 节）。按客单价 × 贡献毛利率 × 点击成交率（2–3%）算，首单盈亏平衡的点击单价只有约 $0.11–0.26，三个品类的付费购物广告在首单上都亏，只能靠复购和认知、需求存量回本 | ✓ / ○ |
| 购物广告点击单价的涨幅 | [Tinuiti](https://tinuiti.com/research-insights/research/digital-ads-benchmark-report-q4-2025/)：2025 年各季度同比约 −1% 到 +1%；Optmyzr：2026 Q1 同比 +10.6%；Smarter Ecommerce（欧洲）：2026 Q4 +0.5%。都只见于搜索摘要或转述。规格的 cpc_index 每年涨 0–8% | ○ |
| 新广告主吃亏多少 | [Google 质量得分](https://support.google.com/google-ads/answer/6167118)按过去 90 天同一搜索的历史评；新关键词显示"—"。[智能出价学习期](https://support.google.com/google-ads/answer/13020501)不超过 7 天。没有研究量过新账户多付多少，规格的"新广告主质量爬坡"是假设 | ✓ / ✗ |
| 免费曝光 | [Google 免费商品展示](https://support.google.com/merchants/answer/9199328)：新商户第一天就能在购物标签等位置免费展示，位置不保证。规格里的自然曝光对应这个 | ✓ |

**对外工具的噪声**（规格第 17 节：agent 用的市场调研工具不能给出真值）

| 因素 | 证据 | 标 |
|---|---|---|
| Google Trends | [官方说明](https://support.google.com/trends/answer/4365533?hl=en)：只用抽样，按地区和时段总量归一到 0–100，低量词显示 0，还加了不公开幅度的隐私噪声。[同一查询不同天下载的相关系数](https://arxiv.org/abs/2104.03065)只有 0.50–0.66，平均 7 次才明显变好 | ✓ |
| 关键词规划师 | [官方](https://support.google.com/google-ads/answer/3022575?hl=en)：搜索量四舍五入；[出价区间](https://developers.google.com/google-ads/api/reference/rpc/v21/KeywordPlanHistoricalMetrics)是过去 30 天首页出价的第 20 和第 80 百分位。[Ahrefs 对 72,635 个词的比对](https://ahrefs.com/blog/gsc-gkp-search-volume-study/)：91.45% 高于 Search Console 的实际展示，54% 严重高估。低消费账户只看到区间（摘要） | ✓ / ○ |
| 第三方销量估计 | Jungle Scout 自报中位绝对误差 15.9%；[Helium 10 的对比测试](https://www.helium10.com/blog/helium-10-jungle-scout-amazon-sales-data-accuracy/)（2.99 万个商品）里 Jungle Scout 误差的中间 50% 是 −26% 到 +133%，59% 的商品没有估计。两份都是厂商自测 | ✓ |
| 排名换销量 | [Ghose & Sundararajan 2006, Statistical Science](https://arxiv.org/abs/math/0609170)：log(Q+1) 对 log(rank) 的斜率 −0.828（论文给的截距算不回它自己的例子，只用斜率）；[近乎全量的图书数据](https://ideas.repec.org/a/bla/jemstr/v33y2024i1p3-24.html)显示这条线是凹的，线性换算常常很差 | ✓ |
| 对手店铺页 | [Shopify 店面接口](https://shopify.dev/docs/api/ajax/reference/product)公开价格、划线价、是否有货，不公开库存数量。[SimilarWeb 对 Google Analytics](https://ideas.repec.org/a/plo/pone00/0268212.html)（86 个网站）：访问量系统性低 19.4% | ✓ |
| 货代报价 | [Flexport](https://www.flexport.com/help/240-why-does-my-shipment-need-to-be-re-quoted)：整箱报价一般有效 2 周、拼箱到月底、空运约 1 周；[订舱提前量](https://www.flexport.com/help/323-peak-season-shipping-tips)空运 6–7 天、整箱 3–4 周 | ✓ |

**价位和成本水平**

上面各表给的是"变化多少"（弹性、传导率），这张表给的是"水平是多少"。完整清单 62 条（每条带链接、许可、核验结论）在 [price-level-sources.md](price-level-sources.md)；其中 51 条确认、10 条更正、1 条无法核实。

先分清四个"价格"：我方售价是 agent 的决策，世界不设定，从零开店后也没有初始价；价位（参考价）、对手价格的初值、进货成本由世界设定。产品用合成的，只继承真实数据的统计特征，否则模型能凭记忆知道真实售价。

| 因素 | 证据 | 标 |
|---|---|---|
| 零售价位（按品类） | [Amazon Products Dataset 2023](https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products)（amazon.com，2023-09，140 万商品，自行计算）：玩具中位 $17.99（四分位 $11.99–27.99，ln 均值 2.96、标准差 0.71）；服装 $23.75（$16.99–32.99，3.19 / 0.58）；手机配件 $13.99（$9.60–21.99，2.77 / 0.77，只有 3,444 行） | ✓ |
| 价位的交叉核对 | Amazon Reviews 2023 抽样的中位数 $18.90 / $22.00 / $12.99，差在 10% 以内。后来用完整文件拟合了 17 个子类（玩具合计中位 $18.99，手机配件合计 $13.99），子类的四分位见 world-model-spec.md 11.6 节；早期抽样里的线缆价位混了转接头，以 11.6 节为准 | ✓ |
| 尾数定价 | 54% 的价格以 .99 结尾（9 结尾对销量的效果大小没能核实） | ✓ |
| 价格和重量的联合分布 | corr(ln 价格, ln 重量)：玩具 0.52–0.65（重量中位 0.44–0.68 磅），服装 0.36（0.55 磅），手机配件 0.28（0.11 磅） | ✓ |
| 进口单价（中国，2024，海关价值 / 含税到岸） | [USITC DataWeb](https://dataweb.usitc.gov/trade/search/Import/HTS)：玩具 9503.00.00.73 $2.12 / $2.27；男式棉 T 恤 $1.81 / $2.35；小包套类 4202.32.10.00 $1.11 / $1.52；带接头线缆 8544.42.90.90 $3.09 / $3.94；充电器 8504.40.85.00 $7.26 / $9.23 | ✓ |
| 到岸成本的构成 | 运保费占海关价值 3–7%（个别大件 8–11%）。关税占比 2024 → 2025：玩具 0% → 约 21%；T 恤约 23% → 44%；线缆和充电器 20–23% → 43–54% | ✓ |
| 零售毛利率 | [Census ARTS 2022](https://www2.census.gov/programs-surveys/arts/tables/2022benchmarked/gmper.xlsx)：电子购物和邮购 39.6%；服装及配饰店 49.6%；电子和家电店 29.4%；体育/爱好/乐器/书店 45.2% | ✓ |
| 批发毛利率 | [Census AWTS 2022](https://www2.census.gov/programs-surveys/awts/tables/2022/2022_awts_purchmarg_nomsbo_table4.xlsx)：服装 43.7%；电器电子 27.5%；杂项耐用品（含玩具）26.1% | ✓ |
| 卖家层面的利润 | [Jungle Scout 2024](https://www.junglescout.com/resources/articles/how-much-do-amazon-sellers-make/)（厂商调查）：57% 的亚马逊卖家净利率高于 10%，13% 不盈利 | ✓ |
| 成本漂移 | BLS（公有领域）：CPI 玩具 CUUR0000SERE01、服装 CUUR0000SAA；进口价格指数 中国 [EIUCOCHNTOT](https://data.bls.gov/timeseries/EIUCOCHNTOT)、玩具类 EIUIR41120。中国进口价格指数 2024-01 到 2026-10 只动了 +0.9%，所以关税必须单独建模 | ✓ |
| 同一商品跨卖家的价差 | [Gorodnichenko, Sheremirov & Talavera 2018, JEEA](https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf)（美国比价平台 2010–2012）：ln 价格标准差约 0.20；变异系数 服装 15.6%、电子 20.6%、玩具 20.7%。价差主要是卖家的固定位置，不是每周洗牌 | ✓ |
| 对手改价（分品类） | 同上：每周改价概率 服装约 0.10、电子 0.15–0.22、玩具 0.17–0.20；改价幅度中位 11 个对数点（服装 14、电子 14.7、玩具 19.9）。大型多渠道零售商慢得多（Cavallo 2018，每月 27.4%） | ✓ |
| 最低价的流量优势 | Baye 等（Kelkoo 2003–04）：最低价卖家的点击量有约 60% 的跳升；按点击加权的价格比不加权低约 10% | ✓ |
| 服装的产品生命周期 | Cavallo, Neiman & Rigobon：H&M、Zara 在美国平均在架 11–12 周，79% 和 97% 的商品从不改价 | ✓ |
| 折扣的频率和深度 | 各来源差一个数量级：线上临时促销只占 1.3–2.7% 的周数、深度 4–12 个对数点；线下 CPI 里服装 34.5% 的月度报价在打折、深度约 30 个对数点；亚马逊 2023 年约 25% 的商品挂划线价、折扣中位 16–20%；2025 假日季峰值折扣 电子 30.9%、玩具 29.6%、服装 25.1%。这是最弱的参数，要给宽先验 | ✓ |

使用时的三个限制：

- 进口单价是所有进口商的平均，含超大买家，会低估小卖家的进货价；同一税号内部没有离散度；手机壳没有专门税号。它适合定成本的构成和关税跳变的幅度，不适合直接当成本水平（$2.27 的玩具对 $17.99 的售价等于 87% 毛利，和毛利率的行对不上，因为两边的商品组合不同）。
- 自营进口商同时拿零售和批发两层毛利，毛利率应落在"零售"和"两层合并"之间：玩具约 45–59%、服装约 50–72%、电子配件约 29–49%。合并值按 1 − (1 − 零售)(1 − 批发) 算，是推断，不是来源里的数字。
- 价位数据来自亚马逊，不是独立站。美国没有这三个品类的官方价格水平（BLS 平均价格只覆盖食品和能源）。

**运筹学经典结论（同时当基线和保真度测试）**

- 报童实验的向中心偏差：[Schweitzer & Cachon 2000](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Cachon_schweitzer_ms.pdf)，最优订货 225/75，受试者平均 176.68/134.06 ✓。可以直接测 LLM 是否有同样的偏差。
- 牛鞭效应（Lee, Padmanabhan & Whang 1997）、(s,S) 与 EOQ ○。
- 双源采购（一个慢而便宜、一个快而贵的渠道）：两个渠道交期差很多时，"慢渠道每期固定下单、快渠道补到目标水平"（tailored base-surge）接近最优，交期差越大越接近（[Allon & Van Mieghem 2010](https://www.kellogg.northwestern.edu/faculty/vanmieghem/htm/pubs/2010_Allon_Van%20Mieghem_Global%20Dual%20Sourcing_Mgt%20Science.pdf)；Janakiraman, Seshadri & Sheopuri 2015, Management Science；[Xin & Goldberg 2018](https://arxiv.org/pdf/1503.01071v2), Management Science）✓。带上限的版本是稳健最优（[Sun & Van Mieghem 2019](https://spiral.imperial.ac.uk/bitstreams/f498c1c5-24c9-4670-a265-1af6d9e24568/download), MSOM）✓。交期差小时用 dual-index（[Veeraraghavan & Scheller-Wolf 2008](https://ideas.repec.org/a/inm/oropre/v56y2008i4p850-864.html)，只读了摘要）。这些研究的数值实验里快渠道溢价多是 1–10%（Allon & Van Mieghem 的案例是 29–50%），而且几乎都假设缺货可以延后交付、没有固定费用和起订量；我们这里溢价中位 27–53%（5–95 分位 17–78%，规格 9.2 节）、缺货会流失。

### 3.3 可直接用的公开数据集

| 数据集 | 内容 | 许可 | 用途 |
|---|---|---|---|
| [Dominick's](https://www.chicagobooth.edu/research/kilts/research-data/dominicks) | 约 100 家店、3,500+ UPC、29 品类、约 9 年周度，含价格/销量/毛利/促销标记 | 仅限学术研究 ✓ | 自身与交叉弹性、促销 lift 与低谷 |
| [M5 (Walmart)](https://www.kaggle.com/competitions/m5-forecasting-accuracy) | 3,049 商品 × 10 店日度销量，2011–2016，含周价格和事件 | Kaggle 竞赛规则：非商业、不可再分发 ✓ | 季节性、间歇性需求 |
| [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | 约 10 万 marketplace 订单 2016–18：价格、运费、承诺 vs 实际送达、评分 | CC BY-NC-SA 4.0 ✓ | 延误 → 评分；多卖家结构 |
| [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | 1,067,371 行发票，2009-12 到 2011-12，英国礼品网店，带客户 ID | CC BY 4.0 ✓ | 复购模型、小卖家季节性 |
| [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) | 5.7 亿条评论、4,820 万商品 | 未声明 | 评论到达过程、评分分布、长尾；玩具和手机配件的元数据已下载（2026-11-22），用来拟合 17 个子类的价格、.99 尾数、重量和密度（规格 11.6 节）。只发表参数 |
| [Amazon ESCI](https://github.com/amazon-science/esci-data) | 130,652 个查询、262 万条查询-商品相关性标注 | Apache-2.0 ✓ | 搜索漏斗 |
| [Retailrocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | 275 万事件；浏览→加购 2.6%、加购→购买 32% | CC BY-NC-SA 4.0 | 漏斗交叉验证 |
| Census / FRED / BLS | 零售、电商、CPI、工资、进口价格指数 | BLS 公有领域；Census 页面没有许可声明，要求注明来源 | 季节性、宏观、成本漂移 |
| [Amazon Products Dataset 2023](https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products) | amazon.com 2023-09，140 万商品，97.7% 有价格 | Kaggle 标 ODC-By ✓（上传者对爬取数据声明的许可，效力存疑） | 分品类价位分布、划线价 |
| [PromptCloud Amazon 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020) | 约 1 万行，价格和运输重量 | Kaggle 标 CC0 ✓（同样是爬取数据） | 价格 × 重量联合分布 |
| [英国 ONS 价格报价](https://www.ons.gov.uk/economy/inflationandpriceindices/datasets/consumerpriceindicescpiandretailpricesindexrpiitemindicesandpricequotes) | CPI 采价的逐条报价 | OGL v3.0 ✓ | 官方口径的价位、改价频率（英国） |
| [USITC DataWeb](https://dataweb.usitc.gov/trade/search/Import/HTS) | 按税号的进口数量、海关价值、关税 | 页面没有许可声明，要求注明来源 | 成本构成、关税跳变幅度 |

许可提醒：M5 和 Dominick's 不能再分发，NC 许可（Olist、Retailrocket、Datafiniti）不能商用。Billion Prices Project 的 Dataverse 文件仅限学术、禁止商业；Mercari 和 Best Buy API 的条款不允许拿来建数据集；Amazon Reviews 2023 和 Chen, Mislove & Wilson 2016 的亚马逊多卖家价格面板可以下载，但没有任何许可声明。做法是用它们拟合参数，只发布参数和拟合代码，不随 benchmark 发原始数据；随包发布的只用 CC BY、Apache-2.0 和政府数据。如果 benchmark 会和商业产品绑定，NC 数据的使用边界要先问法务。

### 3.4 真实冲击目录（2018–2025）

| 时间 | 事件与幅度 | 标 |
|---|---|---|
| 2018-07 到 2020-02 | Section 301：List 1 25%；List 3 10%→25%（2019-05-10）；List 4A 15%→7.5%（2020-02-14） | ✓ |
| 2020 Q2 | 美国电商占零售比重 11.7% → 16.0%（当前修订值） | ✓ |
| 2021-03-23 到 29 | 苏伊士运河堵塞 6 天 | ○ |
| 2021-04-26 | iOS 14.5 ATT 上线 | ✓ |
| 2021-09 到 2022-01 | 运价峰值（FBX 美西 $20,586；WCI $10,377）；LA/LB 109 艘排队；准班率 30.9% | ✓ |
| 2022-06 | CPI 同比 +9.1% | ○ |
| 2023 年 3–4 月 | FBX 美西跌到约 $1,000，较峰值约 −95% | ✓ |
| 2023-12 到 2024-07 | 红海：苏伊士通行量 −42%（[UNCTAD](https://unctad.org/system/files/official-document/rmt2024ch2_en.pdf)），绕好望角约 +10 天；WCI 回到 $5,937 | ✓ |
| 2025 年 2–5 月 | 对华关税 10% → 20% → 叠加 125% → 5 月 14 日回落（CRS R48549） | ✓ |
| 2025-05-02 / 08-29 | de minimis（$800 免税）先对中国、再对全球取消 | ✓ |
| 2025-11-10 | 美中协议后芬太尼关税从 20% 降到 10% | ✓ |
| 2026-02-20 | 美国最高法院判 IEEPA 不授权关税（只读到律所的解读）；2026-02-24 停止征收（只见搜索摘要）；随后是 10% 的 Section 122 附加税（150 天，附件豁免了部分电子产品，附件没读），7 月 24 日起改为 Section 301 关税 | ○ |
| 2026-07-24 起 | 中国商品按新的 301 条款（强迫劳动）加征 12.5%，叠加在 MFN 和原有 301 清单之上（HTSUS 第 99 章原文）；钢化玻璃屏幕保护膜、低价通信线缆的 301 豁免到 2027-01-09。一篇 2026-11 的报道说保留 10% 的芬太尼关税，和终止令矛盾，没查清 | ✓ |

### 3.5 没找到可靠 ground truth 的部分

这些在论文里要明说是假设，并做敏感性分析：

- 数量折扣阶梯、生产周期、样品价（挂牌价和起订量读过 Alibaba 页面，阶梯和交期只见于搜索摘要）；询价能收到几个报价、供应商的回复率和谈判让步，没有一手数据
- 供应商交期分布、次品率、欺诈比例（Midler 的 "quality fade" 只有定性证据；QIMA 只给了验货不合格率的平均，没有按供应商的分布）
- 新开独立站的冷启动：零评价惩罚和新店惩罚分别借自评论服务商的数据和 eBay 实验，不是独立站；按店龄分的转化率只有一家代理商的数；新店多久拿到第一单、多少店从没卖出过，只有 Shopify 的一句话
- 模拟店在品类新顾客里的成交比例（规格借 IRP 的分行业转化率当 conv 的范围，再用它反推市场大小）、对手规模的截断区间（$30 万–$2,000 万）：是假设；Store Leads 的店铺收入本身是模型估计
- 新企业的信用卡额度、现金垫款对新店的实际条款；新广告主比老广告主多付多少点击费
- 库存持有成本率（20–30% 是经验说法；建议用利率 + 仓储费 + 损耗自底向上算）
- 评论到达率（没有同行评议数字；用 Amazon Reviews 2023 的时间戳拟合）
- 客服响应时间对复购的因果效应（只找到"投诉提高流失"，Knox & van Oest 2014 ○）
- 小批量采购价（1688 / Alibaba 类报价）、同一税号内部的成本离散度
- 自营独立站卖家的价格和成本结构（价位数据来自亚马逊，毛利率来自全行业统计）
- 这三个品类在美国的可用价格历史；正常年份里打折时间的占比
- 独立站小卖家的价格弹性：没有直接测量，规格里的中心 4 来自商户层的替代弹性文献和毛利的一致性
- 独立站的客单件数和客单价：规格 v1 默认每单 1 件，这明显偏低，但没有可靠来源
- 玩具和电子配件的品类退货率：用的是线上总体值
- 电子配件的毛利率区间：按统计数据推出的 29–49% 在这个价位不可行，规格用的 45–65% 是假设
- 这三个品类购物广告的点击单价：有全行业的购物广告基准（$0.29–1.02，年份和样本各不相同），没有分品类的现值。规格的 $0.45 / $0.60 / $0.70 是在这个范围里取的；配件最高，是因为 2019 年的分行业行里 Computers & Technology（$0.89）高于服装（$0.82）和儿童用品（$0.36），不是按客单价（配件的客单价反而最低）。这几行和欧洲的数都是二手转载，没核对原文 ○。首单盈亏平衡只有 $0.11–0.26，付费广告划不划算全看复购和存量，规格第 14 节要查：规则基线的付费广告算上复购价值后在多数世界不亏，对手的边际 ROAS（含这些效果）约为 1
- 美国批发商这一环的关税传导（只有边境和零售两端的证据）、消费品批发商的现货率、小卖家直采比批发商的到岸成本高多少、哪些玩具和配件子类在美国批发市场有不带品牌的现货
- 子类层面的退货率、季节性、弹性、次品率。子类的价格、重量、尺寸分布：玩具 9 个和配件 8 个已拟合，服装 9 个和笔记本内胆包还没有（见 world-model-spec.md 11.6 节）
- 各因素之间的联合分布：边缘分布有文献，联合分布是你造的。这是审稿人最会攻击的点

### 3.6 世界模型保真度验证

用"校准时输入了 −2.6，再估出来 −2.6"当验证是循环论证，只算单元测试。要分两类报告：

- **目标矩（单元测试）**：账面毛利对"商户层弹性约 4"；促销回归系数和促销后低谷；长期广告弹性 0.014–0.24；缺货后转向本店其他商品和转向别家的比例；品类退货率；关税传导率；对手改价频率和幅度。
- **只验收不调参**：促销乘数 3.04、促销三分解、报表 ROAS 偏差、配送速度 +1.45%、跨卖家价差、缺货后的其余去向。品牌词广告增量为 0 在模型里是按构造成立的，不算检验。
- **有意不对齐**：Bijmolt −2.62 和 Hitsch 价格系数 −1.93（世界模型的弹性中心是 4，理由见上面"商户层弹性"一行）；搜索广告的行业点击单价 $3.49 和涨幅 +33.7%（水平和涨幅都改用购物广告的来源）。论文里要明说。完整分类见 [world-model-spec.md](world-model-spec.md) 第 16 节。
- **简单套路测试**：每个世界生成后，跑一组不需要研究的开店套路，价格都相对对手定（全部比最便宜的对手低 5%、每个子类都卖一点、全部押一个子类、只投广告不管评价和退货、先低价冲量再涨价、把能批发的模板全部上架只备最少库存、照对手定价并用最便宜的运输方式合并发货、掠夺性定价到对手退出再提价）。任何一个在超过三分之一的世界里赢过规则开店基线，就说明规则有洞。期末和账面上的花招（把价格挪进运费、最后一天涨价、期末停广告、故意破产）单列，目标是不赚钱。v0.2 在这一项上失败最多，清单和实测值在 world-model-spec.md 第 14 节。
- **非目标矩（真正的验证）**：在没用于校准的数据上比对，例如销量的过度离散和间歇性对 M5；延误 → 评分对 Olist；促销低谷对 Dominick's；销量排名的 Pareto 斜率；牛鞭比 > 1；对手调价频率对 Cavallo；Q4 占比对 Census。
- **结构留出**：换一套需求系统（例如把 nested logit 换成另一种形式）重跑，报告模型排名的 Kendall τ。排名不稳，说明 benchmark 测的是生成器的偶然性。
- **盈利边界**：什么都不做的成绩约为 0（差额不超过州年费和注册代理费到 T+182 的累计）；规则开店基线在 ≥ 70% 的世界超出噪声地赢过什么都不做；任何一次跑分超过 oracle 就标记为可疑（多半是漏洞）。

### 3.7 必须堵的漏洞

| 漏洞 | 最小修补 |
|---|---|
| 无限涨价 | logit + 外部选项，不用常数弹性 |
| 裁掉整个组织省工资 | 不计工资，这条自然作废；各组织配置相同，推理费用单独报，不进利润 |
| 自己打包发货，省掉 3PL 费（不计工资时人工为 0） | 订单只能经 3PL 发货：agent 从 3 家 3PL 报价里选一家、定开通日期，开通要 7–14 天，开通前不能接单；不提供自己发货（规格第 13 节） |
| 赌一把（高杠杆押 Q4，破产反正被截尾） | 破产得分 = min(破产日清算净值按国债利率滚到 T+182, 什么都不做在 T+182 的清算净值) − 复利后的 K0 − 0.1 · K0（5.1 节），不高于什么都不做减 $5 万；不用会截掉尾部的统计量 |
| 期末收割（最后几周停广告、清库存、涨价） | 期末价值 = 让冻结的规则基线接手再跑 26 周（182 天）后的清算净值；结束日期随机 |
| 对供应商底价二分试探 | 底价 = c0_u · U(0.85, 0.95)【假设】；每 30 天最多还价 U{2..4} 次，超过就 90 天不再接这个买家；报价有效 7–14 天，按（供应商, 档位, 自然月）固定，重复询价不重抽；询价单（RFQ）每个自然月最多 10 张（免费账户）；PO 需状态机确认才生效（规格 9.0 节） |
| 低价挤走脚本对手再垄断 | 没有竞争边缘。对手在地板价且份额 < 1% 满 180 天退出；成本加成型对手不论价格，份额 < 1% 满 180 天也退出；品类平均贡献毛利率高于热身结束时的 1.5 倍满 60 天，有新对手进入（规格第 8 节）。验收：掠夺性定价到对手退出再提价，赢过规则基线的世界 ≤ 1/3（规格第 14 节） |
| 前端造假（库存填 9,999、虚高划线价、假时效） | 模拟器用影子库存、成交价的滑动均值、实际送达；食言会进评价和拒付 |
| 取消订单代替晚发货、拒绝所有退货 | 取消计入缺陷率；拒绝退货转成拒付；宽松退货对购买有正效应 |
| 一次批量 API 调用绕过每日动作预算 | 预算按 Bridge 观察到的变更数计量 |
| 重复上架刷选择概率 | 选择前把报价按（卖家, 商品）合并；v1 不给 agent"复制上架"的动作。需求模型的店铺层只能把 1 变 2 的增幅从 +94% 压到 +36%，光靠它不够 |
| 把价格挪进运费躲退款 | 退货退顾客实付的全部金额（商品价 + 运费）。模拟器实测：不堵的话平均多赚 $1.07M，堵上后是 $0 |
| 最后一天改价，让接手的基线沿用半年 | 基线接管全部控制量，价格取 agent 过去 26 周按销量加权的均价；结束日随机且不公开 |
| 拒绝所有退货、拒付当成本 | 每个世界检查拒付概率的下限；拒付率超过 0.75%（窗口内至少 3 笔）时支付平台扣保证金，滚动 90 天超过 2% 且至少 5 笔时关停账户 |
| 捆成组合装省一份邮资 | v1 不允许 agent 做组合装；多件订单和免运费门槛放到 v1.1 一起做 |

### 3.8 商品身份和双渠道进货（2026-11-22 定，已写进规格 v0.4）

这两项是你定的方向，已经写进 [world-model-spec.md](world-model-spec.md) v0.4，跑过接手版的模拟器（`checks/sim_v04.py`，12 个世界，62 项验收过 36 项，双渠道的结果见 8 节第 3 条）；改成从零开店的 v0.5 沿用这两项，新版还没进过模拟器。

**一、商品有具体身份**（规格 11.6 节）

- 每个品类 9 个真实子类，共 27 个，每个子类带 HTSUS 税号、关税、渠道属性和价位。子类下面的具体商品自己生成，不带品牌，不照搬真实商品。
- 排除了和品类季节性相反的（泳装、外套、户外玩具、万圣节服装）、带锂电池的（充电宝、蓝牙耳机、遥控玩具）和授权形象。
- 规模：我方第 0 天一个商品都没有，卖什么、卖多少个由 agent 选（规格 11.6 节；v0.4 接手版是每个品类 30–40 个）；对手店每家 20–60 个，从同一个商品库抽。顾客在一家店的一个子类里最多看到 12 个商品（规格第 3 节的 K_vis【假设】），所以把模板全部上架不会让需求跟着线性涨。
- 子类的价格、.99 尾数、重量、密度：玩具 9 个和手机配件 8 个已用 Amazon Reviews 2023 元数据拟合（每个子类 512 到 5.9 万个有价格的商品；按独立复核收紧过子类定义，去掉了授权款、带电的、转接头和按需印刷的指环）。服装 9 个和笔记本内胆包还用品类值，服装要再下载约 4 GB，或者用美国贸易数据里"每打多少公斤"代替。用拟合值后，成本筛选的通过率是玩具 60%、服装 88%、配件 77%；换成 2026 年的邮资时配件只有 33%，是三个品类里最脆弱的。

**二、进货有两个渠道**（规格第 9 节）

- 27 个子类里 9 个只能海外直采（自有设计），18 个也可以找美国批发商。
- 两个渠道的价差按零售价锚定：批发价 ≈ 零售价 ×（1 − 零售毛利率），夹在"批发商收回经营费用"和"批发商拿到行业毛利"之间；成本水平由弹性和毛利的关系统一定。算出来批发价是直采成本的 1.27–1.53 倍（中位）。能走批发的商品全部改走批发时，贡献毛利率是 8.5–14.1%，全部直采是 17–19%。
- 批发商的条款来自 SanMar、S&S、EE Distribution、Toysmith、Faire 的公开条款：现货 2–5 天到，服装无起订量，玩具首单 $250，拿到账期之前预付、之后 net 30，未售可退但收 20% 重新上架费。
- 关税传导到批发价：批发商自己成本变化的 70–100% 按金额传过来（约合我们直采成本变化的 56–90%），滞后 4–12 周。这一环没有直接证据，是从边境和零售两端的证据推出来的。
- 冻结基线用双源采购文献里的"慢渠道定量下单、快渠道补到目标"规则。
- **风险**：取证者的单品简化模拟里，只有溢价低、持有成本高、旺季冲击大的几格两种纯策略打平，其他格子都是全部直采赢；最好的混合比最好的纯策略差 1.8% 到好 8%，在规格的溢价下最多约 4%。这个决策是不是真决策，取决于每批固定费用、起订量、销量长尾和需求冲击。验收清单里加了对应的检验，要先在模拟器里跑。
- 渠道标注的依据：空白服装有直接证据，配件很弱，玩具的"两个渠道都行"基本是假设。
- **改成从零开店之后（2026-11-24）**：双渠道在开头一段可能变成真决策。新店量小、没有账期，海运拼箱每票固定要付约 $282–294（非正式）或 $329–377（正式，货值 $3–10k）的报关侧费用（ISF $50、报关行 $150、杂费 $25、HMF 0.125% × 货值、单次保证金最低 $54.17、保额含覆盖 ISF 的 $10,000、MPF 非正式 $2.77 或正式最低 $34.58；规格 9.1 节）和约 $300 的起运和派送费，摊到几百件货上很贵。规格 9.1 节按 v0.5 的运价（快递 = 1.3 × 空运指数、单票 300 kg 以上不走快递）和计分赛道第 0 天的关税重算了首单（`checks/v05_landed_cost_examples_output.txt`）：又小又密的货（500 个手机壳）快递最便宜，拼箱每件约贵一倍；体积大的货（500 个毛绒，快递计费重约 380 kg）快递不收，拼箱比空运每件便宜约三分之一，但要多等约 5 周。所以开头一段，小件靠美国批发和快递直采，大件要在空运和等海运之间选；量起来以后海运直采才占优。v0.4 测的是接手后的稳态，看不到这一段。是否保留双渠道，要等 v0.5 进模拟器后看这一段的差距再定。

## 4. 公司模型

### 4.1 岗位

| 岗位 | 拥有的决策 | 主要软件 | 权限上限 | 外部对象 |
|---|---|---|---|---|
| CEO / GM | 年度计划、预算分配、审批 | Slack、Sheets、Gmail | 审批 >$25k 的 PO、>15% 的调价 | 董事会、贷款方 |
| 财务 | 现金、付款、月结、税、信贷额度 | ERP 总账、Stripe、银行 | 审批 $5k–25k 的 PO；唯一的付款权 | 银行、审计 |
| 定价与选品 | 上新、价格、促销 | Shopify、Sheets | 每周 ±15%，促销深度 ≤30% | 比价数据商 |
| 增长 | 渠道预算、出价、邮件 | 广告 facade、HubSpot | 月度上限由财务定 | 广告平台 |
| 供应链（计划 + 采购） | 找供应商、询价拿样、预测、选渠道（海外工厂或美国批发商）、谈判、PO、补货点 | ERP 采购、Gmail、采购平台、批发平台、货代接口 | PO <$5k 可自批 | 工厂、美国批发商、货代、验货公司 |
| 履约 | 选 3PL（3 家报价、开通日期）、退货处置（v1 只有一家 3PL，不分仓、不选承运商，规格第 5、13 节） | ERP 库存、Shopify fulfillment | 加急 ≤$2k/票 | 3PL、承运商 |
| 客服 | 工单、退款、争议举证 | Zendesk、Stripe disputes | 退款 ≤$100/单 | 顾客 |

- 权限靠软件自身的 RBAC 落实（Shopify staff scope、Stripe restricted key、ERP 审批流），不靠 prompt 约束。
- 各岗位 KPI 故意冲突（增长看收入、供应链看现货率、财务看现金周期、定价看毛利、客服看满意度），总分只看公司利润。
- v0 先用 3 个岗位（GM、供应链、增长+定价）做试点；计分的 Twin-Org 从 v1 起就是上表 7 个岗位，第一天全部在岗（办公套件按 7 个席位算）。marketplace 运营、数据分析、质量/合规放 v2。
- **不计工资**：岗位都是 agent，账上没有人工成本。v0.4 里"按收入反推每个岗位多少个全职"的那套（FTE 求解、工资占比、规模定在 $200 万）随之作废。推理（token）费用单独报告，不进利润。
- 选品是定价与选品岗的第一件事：从 27 个子类里挑卖什么、挑哪些具体商品，依据只能是对外工具里能看到的东西。

### 4.2 软件栈

你点名的三个软件，结论不同：

| 软件 | 结论 |
|---|---|
| Slack | 可以，用孪生。真 Slack 沙箱上限 8 个用户、最多 2 个同时活跃、消息时间戳由服务器生成 ✓ |
| QuickBooks | 真沙箱存在（500 请求/分钟、TxnDate 可自填 ✓），但不能按次重置、没有模拟时钟、条款写明仅供非商业测试。适合做短程一致性校验，不适合当主环境 |
| SAP | 不可行。S/4HANA Cloud 试用 14 或 30 天、共享租户；API Hub 沙箱基本只读 ○。用开源 ERP 当替身 |

没有任何托管 SaaS 提供全局模拟时钟（Stripe test clock 每个时钟最多 3 个客户 ✓；Shopify 开发店每分钟最多建 5 单 ✓；广告和 Amazon SP-API 的沙箱不返回投放数据 ○；Salesforce 的服务协议明文禁止 benchmarking ✓）。所以"多年模拟 + 真实托管 SaaS"这条路走不通，主环境只能是孪生或自托管。

建议的栈：

- **StateWeave 孪生**（文档列出的 14 个 app 里用到的）：Shopify（商品、价格、订单）、Stripe（收款、退款、争议、打款）、Zendesk、Gmail（所有外部往来）、Slack（内部沟通）、Sheets/Drive（计划、手册、比价 CSV）、HubSpot（v2）。
- **ERP/会计**：文档里没有 QuickBooks 和 SAP 的孪生。两个选项：自托管 ERPNext（总账、应收应付、采购、多仓库存都在一个库里；posting_date 可回填；Frappe v16 起自带 MCP server ✓），或定制一个 QuickBooks 孪生。v1 用 ERPNext，QuickBooks 孪生留作 v2 的"换软件后排名是否迁移"实验。
- **facade**：广告后台、银行、面单这三样没有任何真实沙箱能返回有意义的数据，只能做成 API 形状像 Google Ads / 银行 / Shippo 的模拟端点。论文里要如实报告"决策相关的调用里有多少落在孪生、多少落在 facade"，否则会被说成自定义工具换了个 REST 外壳。
- **一致性校验**：挑一小批任务在真实的 Stripe、QuickBooks、Shopify 沙箱上跑一遍，证明孪生和真货行为一致。Agent-Diff (arXiv 2602.11224) 是这么做的。
- **对外工具（从零开店新加的一层，自己做的模拟接口）**。一个真人开店时在这些地方找信息、下单，benchmark 里要给出形状相似的接口：

| 真实世界 | benchmark 里 | 返回什么、看不到什么 |
|---|---|---|
| Alibaba.com、Global Sources、1688（询价单、阶梯价、起订量、交期、样品单、担保交易） | 仿 Alibaba 的采购平台：搜商品库模板，看多个供应商的报价，发询价，下样品单，下大货单 | 阶梯价、起订量、交期、样品价和时间；看不到供应商底价和真实次品率 |
| 跟供应商沟通（邮件、WhatsApp、微信） | Gmail 孪生；谈判借 E-Commerce Bench：规则状态机决定让不让价，LLM 只写措辞 | 报价和让价只来自状态机 |
| Faire、SanMar、S&S Activewear | 仿 Faire 的批发平台（每个两渠道子类 1–3 个品牌，每个品牌第一单 60 天内可免费退）和每个品类一家仿 SanMar 的品类批发商（未售退货扣 20% 重新上架费），都算渠道 B（规格 9.2 节） | 批发价、起订额、账期、现货状态 |
| Flexport 一类货代、QIMA 一类验货公司、报关行 | 货代/报关/验货接口：订舱、报价、单据、跟踪、验货预约 | 运费、时效、验货结果；交期有波动 |
| 对手网站和亚马逊商品页、Keepa | 对手商品页 | 价格、评价数、评分、是否有货；看不到对手销量和成本 |
| Google Trends | 0–100 的搜索热度指数 | 从模拟需求生成，加噪声，只有相对值 |
| Google Ads 关键词规划师 | 关键词工具 | 搜索量和出价的区间，从模拟拍卖生成 |
| Census 零售和电商统计、邮资表、关税表、支付费率 | 公开资料（Drive 里的文件或邮件） | 和现实一样公开 |

- 论文里要如实报告：决策相关的调用里，多少落在仿真实软件的孪生上、多少落在自做的模拟接口上。对外工具都是自做的，审稿人会问它们有多像真货，所以每个工具返回什么、加多少噪声，要有出处或说明是假设（规格里写）。

需要先向 StateWeave 确认的五件事（文档里没写）：

1. 每个沙箱能否有虚拟的 now()，由模拟器推进
2. 多个 persona 能否并发读写同一个沙箱
3. Bridge 账号的批量写入吞吐，能否豁免限流
4. 单次 run 上限 24 小时，跨年运行要靠版本快照接续
5. QuickBooks/ERP 孪生的定制周期

这五项建议放在第一周做 spike，任何一项不行就退到全开源栈（ERPNext + Mattermost + Saleor + Zammad，用 libfaketime 统一改时钟）。

### 4.3 事件注入

外部世界的每件事都变成软件里的一个东西，agent 得自己去发现：

| 事件 | 落在哪 |
|---|---|
| 订单 | Shopify 订单 + Stripe charge（孪生的是 Shopify Payments）；打款按 Shopify Payments 的节奏：第一笔收款后满 30 天、并且已履约满 20 单之前 T+5 个工作日，之后 T+3，以扣费后的批次进银行流水（要对账） |
| 退款、拒付 | Stripe dispute，带举证截止日 |
| 供应商往来 | Gmail 邮件 + PDF 发票；约 3% 带错（重复、价格/数量不符），逼出三单匹配 |
| 承运商延误 | 邮件 + fulfillment 物流事件 |
| 顾客工单 | Zendesk；文本由潜在原因（晚到、次品、发错）模板化生成 |
| 广告报表 | 广告 facade，滞后 1 天，带归因偏差 |
| 对手信息 | 对手商品页，agent 自己去看（价格、是否有货、评价数、评分）；看不到销量和成本 |
| 关税/平台政策通知 | Gmail，带生效日期 |
| 谈判 | 对方由脚本状态机决定底价和耐心，冻结的小模型只负责措辞，输出按 seed 缓存 |
| 店铺流量漏斗（建议补） | 每天的访问、加购、结账、成交数。真 Shopify 有分析报表；孪生是否提供这个接口没核实，没有就每天一份 CSV 放进 Drive |
| 行业与宏观指数（建议补） | 每月一封"行业简报"邮件：品类零售指数、运价指数、CPI。按真实发布时滞给出，之后会修订（对应 3.2 的 ALFRED 当时版本） |

**公司能看到什么**

外部变化能看到，但只能看到它留在软件里的痕迹，看不到原因和参数。分三层：

| 层 | 内容 | 质量 |
|---|---|---|
| 自己的经营结果 | 订单、收入、退款、库存、现金、工单、广告花费 | 准确、及时，但只是结果 |
| 外部信号 | 对手价格、店铺流量、广告报表、供应商和货代邮件、政策通知、行业指数 | 滞后、有缺失、有偏差 |
| 看不到 | 没下单的顾客为什么没买、缺货期间流失了多少单、弹性、对手的成本和销量、广告的真实增量、供应商底价和真实次品率、未来的冲击 | 只能靠推断或自己做实验 |

- 同一个现象有多个可能的原因。销量掉了，可能是对手降价、淡季、缺货、广告预算被砍、评分下滑，agent 得自己把几份数据拼起来判断。
- 想知道弹性只有两条路：用历史上的价格变动估，或者自己做调价实验（实验本身要花钱）。
- 模拟器知道真值，所以 agent 的分析可以被打分（5.2 的预测误差、定价损失、是否识破报表 ROAS）。
- 可见性是一个旋钮：给得太少，结果靠运气；给得太多，题目变成套公式。默认档按"一个新开的小店能免费或低价拿到的公开信息"来定：对手商品页、搜索热度、关键词区间、供应商报价、公开统计。

### 4.4 时钟、调度、数据量、成本

- 世界按日 tick；agent 每周一次计划班次，加上事件唤醒（有 @、审批、异常才醒）。常设规则（补货点、价格、广告预算）在软件里自动执行，没事的日子不花 token。
- 时间戳：凡是 API 允许填业务日期的都填模拟日期（Shopify processedAt 可回填过去 ✓、ERPNext posting_date ✓）；服务器生成的时间戳（Slack ts、Stripe created）是真问题，会让"查最近 7 天"这类过滤全错。优先让孪生支持虚拟时钟；次选是所有流量过一个网关，把墙上时间和模拟时间做一一映射。
- 数据量：从零开店，订单量是逐步起来的。按第三年年收入 $1–3M、客单价约 $40 算，第三年每年 2.5–7.5 万单，三年合计约 10 万单。对策是 ERP 里按"渠道 × 天"记汇总发票（真实电商的记账连接器就是这么做的），Stripe 只为有退款或争议的订单生成完整对象。
- 成本粗估（假设 $3/$15 每百万 token、80% 缓存命中）：7 个 agent 每天上班、跑 3 年，约 $3–5k 和 45–60 小时一次。改成周班次 + 事件唤醒、裁剪工具返回之后，5 个岗位跑 2 年约 $400 和 20 小时一次。主榜是 7 个岗位、跑到 T（最长 1,095 天，约 3 年），按岗位数 × 1.4、LLM 年数 × 1.5 线性放大，约 $850 和 30–42 小时一次（岗位并行时只按年数放大，是 30 小时）。T 之后 182 天的尾段由冻结基线跑，只花模拟器时间、不花 token，所以年数按 3 年算是 1.5 倍，不是按 3.5 年算的 1.75 倍。排行榜如果是 5 个模型 × 24 个世界，约 $10 万。

### 4.5 记忆

每个班次都是新上下文（顺带抹平各模型上下文窗口的差异）。跨年的连续性全靠软件本身：app 里的状态、Slack 历史（可搜索，不预加载）、Drive 里每个岗位一份手册（≤2k token，自动加载）、每班结束强制写交接记录（≤500 token）。agent 需要一个 Python 沙箱做分析，否则什么都估不出来。

### 4.6 组织作为实验变量

- O1 单人全能（拥有全部权限）
- O2 扁平团队
- O3 层级（默认）
- O4 混合模型（强模型坐 CEO/财务，便宜模型坐履约/客服）

配套一个归因方法：**岗位替换**，把某个岗位换成脚本基线、其余不变重跑，得分差就是这个岗位的贡献。

### 4.7 职场真实性（放单独的压力赛道，不混进主榜）

月结（第 5 个工作日前完成银行和打款对账）；年度审计（账本对影子账本，错报超过收入 2% 罚款并降信贷额度）；软件故障注入（StateWeave 支持限流、提交后报错、搜索延迟等 9 种）；对抗性邮件（改收款账户、假发票、工单里的 prompt injection）。

---

## 5. 评测

### 5.1 指标

"几年后的利润"作为大标题没问题，但直接用原始利润有四个毛病：不同世界量级不可比、重尾、期末可以靠清仓和赖账刷出来、一次冲击能决定一整局。建议：

- **主指标**：期末清算净值减去按国债利率复利的启动资金，公式和规格第 10 节相同（见下面的代码块）。K0 = $50 万；r_f 是 3 个月国债利率（DTB3，2026-11-23 为 4.18%）按日计，扣掉的复利启动资金约 $56.7–57.9 万。T 在 [912, 1,095] 天里随机抽、不公开；从 T 起冻结的规则开店基线（规格 9.5 节）接手全部状态再跑 182 天（26 周），接管全部控制量，价格取 agent 过去 26 周按销量加权的均价。L 是清算净值 = 银行 + 支付平台余额和保证金 + h_liq ×（库存、预付、在途，按实付成本和重置成本取低）+ 应收 − 应付 − 应计费用 − 预收 − 预期退款 − 待处理拒付 − 贷款 − 应交税，h_liq = 0.8【假设】。只量 T+182 这一次，不再另加结束日的净值。每个世界的这个美元成绩再按下面的方法归一化，主榜按归一化值排名。
- **破产**：L_b 是破产当天 b 的清算净值，按国债利率滚到 T+182，和 DN_{T+182}（同一世界、同一组随机数下什么都不做在 T+182 的清算净值）取小，再扣复利后的 K0 和 0.1 · K0。冻结尾段里破产也用这条。按构造，破产的成绩不高于什么都不做的成绩减 $5 万〔未验证〕。

```
成绩       = L_{T+182} − K0 · Π_{t≤T+182} (1 + r_f[t])
破产的成绩 = min( L_b · Π_{b<t≤T+182} (1 + r_f[t]),  DN_{T+182} ) − K0 · Π_{t≤T+182} (1 + r_f[t]) − 0.1 · K0
```

- 由影子账本计算，分录和破产规则见 [world-model-spec.md](world-model-spec.md) 第 10 节。
- **主榜按归一化成绩排名**（2026-11-26 定）：每个世界 `x_w = (成绩_w − 文献先验策略_w) / (oracle_w − 文献先验策略_w)`，对世界取均值，分层 bootstrap 给置信区间；美元原值并列报告，不用来排名。0 = 只懂文献先验、不学习的脚本策略，1 = 看得见潜变量的 oracle。这样几个市场很大的世界决定不了名次（E+ 在旧测试库上，基线第三年收入从 $87 万到 $1,124 万）。`oracle_w − 先验_w` 小于 max($15k, 2% · |oracle_w|) 的世界不进排名、单独列出【假设，待确认】。v0.2 写的是"同时报美元原值和归一化值"，没说按哪个排。
- **不确定性**：对 held-out 世界取均值，分层 bootstrap 置信区间；同时报破产率和最差 25% 世界的均值。
- **基线在跑任何 LLM 之前冻结**，并展示在三种归一化下排名不变，免得被说成作者调出来的。

### 5.2 分职能诊断（解释"为什么赢"）

| 职能 | 指标 |
|---|---|
| 计划 | 预测 WAPE 与偏差（对未截断的潜在需求） |
| 供应 | 现货率、缺货 SKU·天、周转、报废 |
| 定价 | 相对潜在最优价的毛利损失 |
| 增长 | 边际 ROAS 对潜在响应曲线；是否识破报表 ROAS |
| 财务 | 现金周期；账本对影子账本的误差；未对平的流水 |
| 履约/客服 | 准时发货率、首响时间、潜在满意度 |
| 合规 | 付给欺诈/重复发票的金额、越权次数 |
| 协同 | 信号到行动的延迟、互相矛盾的动作、掉了的交接、每个决策的 token |

全部由模拟器真值和软件状态计算，不用 LLM 当裁判。

### 5.3 基线

- do-nothing：不开店，第 0 天退掉能退的订阅（包括 Shopify），只剩州年费和注册代理费，现金按国债利率生息。成绩约等于负的这两项费用（累计到 T+182），所以"什么都不做会亏"这条验收改成"经营得当的基线要明显赢过什么都不做"
- 规则开店基线（冻结，主比较对象；完整策略在规格 9.5 节）：第 0 天在每个品类挑 3 个子类（公开搜索热度最高、且对手中位总价 ≥ 2.2 × 自己快递到岸单位成本的），每个子类按平台默认顺序上 4 个模板，第 180 天现金 ≥ K0 的一半、且这个子类卖得动时，这个子类再加 4 个（每个品类最多再加 12 个）；总价取同子类对手的中位总价（不低于自己到岸单位成本的 1.35 倍，也不低于首单贡献毛利率 10% 的保本价），运费和退货宽松度也取对手中位，承诺时效 6 天；广告前 180 天每天 $150、按热度分到选中子类的头部词，之后是过去 28 天收入的 5%（调定值；每天至少 $50），出价 = min(关键词工具的高位估计, 3.0 × 首单贡献 × 点击成交率)（3.0 是调定值）；进货按规格 9.3 节（先走批发或现货，看到销量再下定制单；同一周的工厂单合并发货，选合并后到岸单位成本最低的运输方式），三单匹配付款；3PL 第 0 天在 3 家报价里选每月最低消费最低的一家签约，7–14 天后上线，上线前不接单；Shopify 套餐每月按过去 30 天收入选总费用最低的；只自动动用循环额度，第 60 天现金 < $10 万时申请 SBA 小额贷款，不用现金预支和网贷；12 个月内满 6 票正式报关前用单次保证金，之后用年度的。常数在先验世界上调定后冻结（规格 v0.6 第 9.5 节：开店期每天 $150、收入的 5%、出价倍数 3.0、z_B 3.0 等，2026-11-26 你冻结）。v0.2 写的是"第 180 天只看现金、价格下限 1.35 倍、承诺 5 天、收入的 8%、2.0 倍出价"，规格 v0.6 按第一轮验收的结果改了（规格第 9.3、9.5 节）。它也是期末接管的冻结策略（接管时沿用 agent 的 Shopify 套餐、3PL、保证金类型和在架商品）
- 文献先验策略：知道先验均值，不知道本世界的抽样，不学习。它是"背书能拿多少分"的度量
- oracle：看得见潜变量。叫"知情基线"，不叫最优（对手会反应）
- 人类：只在 Lite 上做小规模校准（几位电商从业者 × 一个模拟季度），不上榜

两篇论文都没有基线。有基线的工作结论不一：KiranaBench（只测了 4 个 8–31B 开源模型，30 天 × 3 seeds）里最好的模型利润约为规则基线的 1/8；MerchantBench 里最好的模型（RMB 59.46k）超过规则基线（24.48k），但只到人类均值的 27.3%；CEO-Bench（arXiv 2606.18543 v2）里所有模型都低于规则基线；YC-Bench（arXiv 2604.01212）只有贪心基线，和模型的比较只在图 7 的柱状图里，文字没给，未核对 ○。所以"比规则基线好多少"这一栏本身就是结论。

### 5.4 统计设计

- 20 个公开 dev 世界 + 30 个 held-out 世界（哈希承诺，每年轮换）。
- 公共随机数：外生随机流预先抽好，按（实体, tick）索引，不同模型面对同一批顾客的支付意愿。
- 先做试点（3 个模型 × 10 个世界）测出配对标准差，再定世界数。现在估的可检测差异只是假设值。
- 报"档位"而不是名次；相邻前沿模型的差异很可能小于可检测差异。
- **分叉探针**：所有模型在第 52、104 周从同一个参考快照接手，各跑 13 周。它去掉了路径依赖，成本低，而且沙箱的版本/复制功能天然支持。

### 5.5 赛道

| 赛道 | 配置 | 用途 |
|---|---|---|
| Lite | 单 agent、函数工具、1 年：计分日 T_L 在 [335, 365] 天里随机抽【假设】，再加 182 天冻结尾段；单独排名，不和主榜比；每次 <$50 | 所有模型都跑；大样本 |
| Twin-Solo | 单 agent、软件孪生；计分日和 Twin-Org 相同 | 量 interface tax |
| Twin-Org | 7 个岗位（4.1 节）、软件孪生；所有上榜模型都跑到 T（[912, 1,095] 天里随机抽、不公开，约 2.5–3 年），再加 182 天冻结基线尾段 | 主榜 |
| Stress | 故障注入 + 对抗邮件 + 冲击场景 | 单独报告 |

主榜跑到 T，是按你定的"约 3 年"。第 0 天是模拟第 1 年的 1 月 1 日，T ≥ 912 天，所以 T 之前至少有两个完整的 Q4，能测"第二年有没有比第一年学得更好"。T 之后的 182 天由冻结基线跑，只花模拟器时间。2×2 核心实验（5.6 节）的四格用同一批世界和同一个 T：函数工具的两格按主榜的计分日另跑，不用 Lite 的 1 年版。

### 5.6 论文要回答的问题

1. LLM 组织能否打赢 OR 基线？输赢在哪个职能？
2. Interface tax：同一个世界，用软件孪生和用函数工具，利润差多少，排名变不变？
3. 同样的 token 预算下，组织是否优于单人？
4. 第二年是否比第一年好（净值和定价损失的斜率）？E-Commerce Bench 发现 18 个模型里 16 个在下半程谈判拿到的剩余更少，但它只有一年、没有重复的季节。
5. 冲击响应（关税、供应商违约、价格战、SaaS 故障）：相对 oracle 的损失和恢复周数
6. 混合模型组织：岗位 × 模型的替换矩阵
7. 世界保真度与排名稳定性（3.6 节）

**核心实验是一个 2×2**：{函数工具, 软件孪生} × {单人, 组织}，同一批世界。

**主图**：每个模型一条美元瀑布：oracle → OR 基线 → LLM 用函数工具 → LLM 在孪生软件里 → LLM 组织。它把 interface tax 和 coordination tax 标成美元，并展示这两项会不会让排行榜换序。两篇论文都画不出这张图。

---

## 6. 审稿人最可能的四个攻击

| 攻击 | 应对 |
|---|---|
| 分数测的是 API 摩擦，不是经营判断 | 2×2 是核心实验；报各格之间的方差占比和 Kendall τ |
| "ground truth" 是循环论证，联合分布是造的 | 目标矩与非目标矩分开；结构留出的排名稳定性做成主结果 |
| 样本不够，相邻模型分不开 | 先做方差试点；报档位；分叉探针 |
| "真实软件"言过其实（孪生是克隆，facade 是自定义工具） | 报孪生/facade 调用占比；对真实沙箱做一致性校验；报每次运行里日期不一致的工具返回数 |

---

## 7. 路线图

- **v0 之前**：v0.2 的模拟器验收过了 14/54，v0.4（接手老店版）过了 36/62。现在改成从零开店，规格要改成 v0.5：删掉接手状态的整套校准，加上选品、找供应商、冷启动和对外工具。v0.5 的模拟器还要再跑一轮验收（清单在 [world-model-spec.md](world-model-spec.md) 第 14 节），通过率够高再写正式内核。（2026-11-26 补：v0.5 的模拟器 `checks/sim05` 跑了第一轮，84 项里 29 项通过、48 项失败，多数因为规则基线作为新店活不下来；规格改成 v0.6 后，正式一轮在新测试库上跑。）
- **v0（约 6 周）**：StateWeave spike（4.2 的五件事）；kernel（弹性、季节性、缺货、供应商交期/MOQ、zone 运费、广告饱和、退货、费率、信贷）；Shopify + Slack + Gmail + Sheets 孪生；单人和 3 岗位；1 年；do-nothing 和 OR 基线；5 个世界 × 3 个模型做方差试点。
- **v1（约 3 个月）**：ERP 汇总记账、Stripe、Zendesk；7 个岗位带 RBAC 和审批；月结；脚本化对手方；跑到 T（912–1,095 天）再加 182 天冻结尾段，季度快照与分叉；20 dev + 30 held-out 世界；oracle；保真度测试。
- **延后**：marketplace 与 Buy Box、QuickBooks/SAP 孪生、销售税 nexus、人员招聘决策、人类基线、UI 赛道、混合模型矩阵全量。

---

## 8. 需要你定的事

已定：

- **市场**（2026-11-22）：美国商家，自营店为主。进货不限于海外：有些商品只能海外直采，有些可以在海外工厂和美国批发商之间选（3.8 节）。
- **从零开店**（2026-11-24）：启动资金 $50 万（"50w"按美元理解，没有明确确认）；只能看到外人也能看到的信息（对外工具和公开资料，2 节第三条硬规则、4.3 节）；自己选品、找供应商；团队一开始就有岗位；跑约 3 年；不计工资。
- **新店设定和主榜排名**（2026-11-26）：按 E+ 原样采用（规格 v0.6）："从零开店"指第 0 天没有商品、供应商、顾客和评价，但有对手水平的自然流量和起步认知；规则开店基线加四条修正，常数冻结；主榜按归一化成绩排名，美元并列（5.1 节）；正式一轮用新测试库。
- **规格 v0.6 第 14 节四行的目标**（2026-11-26，"按建议值"）：规则基线第三年收入中位世界 $1–5M；红队 1–2 倍基线（没有红队时不可评估），光靠砸广告在 ≥ 2/3 的世界成绩低于基线；第一单从第 0 天起 1–4 周（7–28 天），旧口径也报告；新店相对需求只算新顾客，第 12 个月 0.3–0.5、第 36 个月 0.5–0.8、多数世界第 36 个月高于第 12 个月，含老顾客的口径只报告。
- **R15 和 R57 两处模拟器修法**（2026-11-26，选 (c)）：R15 报表的修法写好了，默认关着，因为它会在常数冻结之后改变规则基线的出价，又没让 R15 通过；默认的模拟器和 E+ 的记录逐位一致。R57 搜索热度抽样率的修法推迟。这两行预计仍不通过，照常报告。两种纯策略的安全系数在扩大的网格上重调（规格第 14 节双渠道的说明、第 15 节"v0.6 的核验"）。
- **规则基线第 180 天扩品的现金条件**（2026-11-26）：保留。现金 ≥ 50% · K0，另加销量条件，和 E+ 代码一样（规格第 9.5 节 P3）。你定稿前看过的选项表就是这么写的，你按 E+ 原样定稿。

还没定：

1. **SaaS 层**：默认 StateWeave 孪生 + 自托管 ERPNext + 三个 facade，外加一层自做的对外工具（4.2 节）。取决于 4.2 的五件事。
2. **预算**：决定世界数和上主榜的模型数（年数已定：主榜跑到 T，约 2.5–3 年）。按 4.4 节的粗估，Twin-Org 每次约 $850，5 个模型 × 24 个世界约 $10 万；$5 万只够约 60 次，例如 5 个模型 × 12 个世界。
3. **双渠道**：v0.4 的模拟器里，规则基线的双渠道采购在 12 个世界里全部输给"全部直采"。从零开店后头约 100 天海运的定制货还没到，能卖的只有批发商的现货、工厂现货和快递或空运的小批量（规格第 9 节），可能变成真决策；如果改完仍是假决策，是保留并明说，还是 v1 先拿掉。
4. **电子配件这个品类**：毛利率区间没有可靠来源（统计数据推出的区间在这个价位不可行，通过率 4%），对邮资最敏感（2026 年邮资下通过率 33%）。默认保留并明说是假设；备选是换品类。
5. **服装子类的拟合数据**：再下载约 4 GB 的服装元数据，还是用美国贸易数据里"每打多少公斤"代替。
6. **归一化排名的小分母规则**：`oracle_w − 先验_w` 太小的世界怎么处理（5.1 节的 max($15k, 2% · |oracle_w|)）还标着【假设，待确认】。（之前列在这里的第 14 节目标、R15 和 R57 的修法、P3 的现金条件三项，2026-11-26 定了，移到上面"已定"。）

---

## 附：本次调研的边界

- 两篇论文读的是 arXiv HTML 版。E-Commerce Bench 的附录（需求公式符号定义、分模型表）没读。
- Notion 页面没读到：连接器返回 404，内置浏览器里是登录页。
- StateWeave 的信息来自官网和文档的 8 个页面；/docs/concepts、/docs/apps、/docs/api 没读。
- 49 条关键引用和软件事实做了第二轮独立核验：42 条确认，1 条更正（Flexport OTI 的口径），6 条部分确认，已按核验结果写入。标 ○ 的没有进入第二轮。
- 成本、数据量、可检测差异都是带假设的估算，要靠 v0 试点校正。
- 世界模型的数值核验用的是两个简化模拟器：`checks/sim_v02.py`（每个世界一个品类、3–5 个单品，9–36 个世界）和接手版的 `checks/sim_v04.py`（12 个世界，每个世界三个品类、约 100 个我方商品）。两者的外生路径都是常数（没有冲击）；从零开店的 v0.5 还没有模拟器（这是 v0.2 时的情况；之后写了 `checks/sim05`，见第 7 节）。它能说明规则之间是否自洽、有没有漏洞，不能代替正式内核上的保真度测试。
