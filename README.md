# ecommerce-world-sim：让 LLM 从零经营一家美国网店

这个仓库包含两部分：

- **模拟世界 `sim05`**（规格 v0.6，E+ 定稿）：需求、广告、对手、供应、物流、售后和账本，附带生成好的世界文件。
- **两种 LLM agent**，在同一个世界里经营同一家店约 3 年（模拟时间）：

| 方式 | 代码 | 组织 | 每天的工作 / 调研分钟 |
|---|---|---|---|
| multi-agent | `agent05/` | 7 个岗位（gm、ops、merch、controller、cs、sourcing、growth），各有自己的上下文和笔记，靠消息协作 | 每岗 480 / 240 |
| single-agent | `agent05solo/` | 1 个 agent 管全部字段和工具，没有消息 | 3360 / 1680（7 个岗位之和） |

## 快速开始

需要 Python 3.13（最低 3.11）、bash 和 git，在 macOS 上测试过。依赖不用自己装：脚本第一次运行时会建好 `.venv` 并装上锁定的版本。

**1. 离线检查**（不用 key，不花钱）

```bash
./scripts/check.sh
```

两种方式各跑 10 天，最后打印 `OK` 就说明环境没问题。

**2. 填 API key**

模型可以走 Tinker、Amazon Bedrock、Gemini API 或阿里云百炼（Model Studio），用哪个就填哪个。先复制模板（`.env` 不会进 git）：

```bash
cp .env.example .env
```

- **[Tinker](https://tinker.thinkingmachines.dev)**：填 `tinker_key=`，或者设环境变量 `TINKER_API_KEY`。
- **Amazon Bedrock**：填 `AWS_BEARER_TOKEN_BEDROCK=`（在 Bedrock 控制台生成的 API key），或者填 `AWS_ACCESS_KEY_ID=` 和 `AWS_SECRET_ACCESS_KEY=`（两种都填时用后者）。也可以都留空，用平常的 AWS 凭证（`aws configure`、环境变量或机器自带的角色）。账号要有对应模型的使用权限。一局可能跑几天，请用长期有效或会自动更新的凭证。
- **[Gemini API](https://aistudio.google.com)**：填 `GEMINI_API_KEY=`。Gemini 4 没有免费额度，要开通付费。
- **阿里云百炼国际站（新加坡）**：填 `DASHSCOPE_API_KEY=`。key 要在新加坡地域生成；用别的地域或专属工作空间地址时，改配置里的 `base_url`。

**3. 选一个脚本，直接跑**

每个脚本同时跑 3 局完整的：都在世界 39、同一个运行种子（0）里从第 0 天跑到结束，最后打印每局成绩和平均分。3 局的世界和随机过程完全一样，成绩的差别只来自模型自己每次的回答不同。只想跑 1 局就加 `--repeats 1`。

Tinker：

| 模型 | multi-agent | single-agent |
|---|---|---|
| Kimi-K3.1-Pro | `./scripts/run_multi_kimi.sh` | `./scripts/run_single_kimi.sh` |
| DeepSeek-V4.1-Flash | `./scripts/run_multi_deepseek.sh` | `./scripts/run_single_deepseek.sh` |
| Qwen4-35B-A3B | `./scripts/run_multi_qwen.sh` | `./scripts/run_single_qwen.sh` |

Amazon Bedrock：

| 模型 | 上下文（token） | multi-agent | single-agent |
|---|---|---|---|
| Kimi K3.1 Pro (Highspeed) | 100 万 | `./scripts/run_multi_aws_kimi.sh` | `./scripts/run_single_aws_kimi.sh` |
| Claude Opus 5.6 | 100 万 | `./scripts/run_multi_aws_claude.sh` | `./scripts/run_single_aws_claude.sh` |
| GPT-6.2 Sol | 105 万 | `./scripts/run_multi_aws_gpt62_sol.sh` | `./scripts/run_single_aws_gpt62_sol.sh` |
| GPT-6.3 Astra | 105 万 | `./scripts/run_multi_aws_gpt63_astra.sh` | `./scripts/run_single_aws_gpt63_astra.sh` |
| GLM 5.4 | 100 万 | `./scripts/run_multi_aws_glm54.sh` | `./scripts/run_single_aws_glm54.sh` |
| Qwen3 Next 80B | 25.6 万 | `./scripts/run_multi_aws_qwen.sh` | `./scripts/run_single_aws_qwen.sh` |

Gemini API 和阿里云百炼（这两家的最新大模型 Bedrock 上没有）：

| 模型 | 上下文（token） | multi-agent | single-agent |
|---|---|---|---|
| Gemini 4 Carbon | 105 万 | `./scripts/run_multi_gemini4_carbon.sh` | `./scripts/run_single_gemini4_carbon.sh` |
| Qwen4 Max | 100 万 | `./scripts/run_multi_qwen4_max.sh` | `./scripts/run_single_qwen4_max.sh` |

三个 Qwen（Tinker 的 Qwen4-35B-A3B、Bedrock 的 Qwen3 Next 80B、百炼的 Qwen4 Max）是不同的模型，成绩不能当成同一个模型比。Bedrock 的 Qwen3 Next 每次最多输出 8K token。

这些 Bedrock、Gemini 和百炼的脚本都没有跑过完整一局，目前的情况：

- GLM 5.4、GPT-6.2 Sol：single-agent 和 multi-agent 都真跑通过 3 天的短局。
- Kimi K3.1 Pro (Highspeed)、Qwen3 Next 80B：只真跑通过 3 天的 single-agent 短局。
- Claude Opus 5.6、GPT-6.3 Astra：还没有真跑过。
- Gemini 4 Carbon、Qwen4 Max：还没有用真 key 跑过（Gemini 只在本机假服务器上跑通过）。

第一次用请先真跑 3 天（只跑 1 天不会调用模型）：

```bash
./scripts/run_single_aws_kimi.sh --horizon 3 --repeats 1 --out results/try-aws-kimi
```

常见报错：

- `... is not available for this account`：这个 AWS 账号还没有该模型的权限，要在 AWS 那边开通。
- `explicit deny in an identity-based policy: ...RequiredTagsPolicy`（或类似名字）：这个账号要求用带标签的 inference profile。按账号管理员给的标签建一个，再把 ARN 填到 `.env` 里对应模型的 `AWS_BEDROCK_ARN_...=`：

  ```bash
  aws bedrock create-inference-profile --region us-east-1 --inference-profile-name <名字> --model-source copyFrom=<模型或系统 profile 的 ARN> --tags key=<标签名>,value=<值>
  ```

- `not authorized to perform the required AWS Marketplace actions`：账号还没订阅这个模型（第一次可能能通，几分钟后开始被拒）。请有 Marketplace 权限的管理员开通，Claude 还可能要先填用途说明。
- `Your account is currently being verified`：新账号还在审核，等 AWS 审核完再跑。
- 反复出现 `Too many tokens, please wait before trying again`：账号的 Bedrock 用量配额太低，先在 AWS 控制台的 Service Quotas 里看实际额度；新账号可能是 0 且不能自己调，要开 support case。脚本会自动等待重试，最长 3 小时。

**没有设花费上限**：脚本一启动就开始计费，直到 3 局都结束。一局可能要跑几天、花几百美元，贵的模型跑 multi-agent 可能上千；**默认 3 局，花费就是 3 倍**。按 Ctrl-C 会把 3 局一起停掉。3 局同时跑也更容易碰到平台的用量限制，脚本会自动等待重试；一直被限就改成一局一局跑（`--rep 0`、`--rep 1`、`--rep 2`）。请留意所用平台账户的用量，并让机器保持唤醒（远程机器上建议放在 `tmux` 里）。

## 运行选项

脚本后面可以加参数，例如先真跑 3 天试试：

```bash
./scripts/run_single_kimi.sh --horizon 3 --repeats 1 --out results/try-single-kimi
```

| 参数 | 作用 |
|---|---|
| `--world 40` | 换世界，可选的见下面"12 个世界" |
| `--repeats 5` | 同时跑几局，默认 3，编号从 0 开始（文件夹名里的 `r0`、`r1`、`r2`） |
| `--rep 1` | 只跑编号为 1 的这一局，比如补跑失败的那局 |
| `--run-seed 1` | 换运行种子，默认 0。世界不变，顾客到达等随机过程换一套 |
| `--horizon 3` | 只跑这么多天。短跑的分数不能和完整局比 |
| `--out <文件夹>` | 换输出文件夹，默认 `results/<multi 或 single>-<模型>`，Bedrock 是 `results/<multi 或 single>-aws-<模型>` |
| `--usd-cap 100` | 想限制花费时再加（美元），是每一局的上限。到了上限 agent 就不再做任何动作，分数会失真 |

**中断后续跑**：直接重跑脚本会从第 0 天重新开始（旧记录会改名保留）。要接着跑，就指定断掉那局的文件夹和它的编号，并换一个输出文件夹，一次续一局；录下的调用只重放、不重新计费，然后接着真跑：

```bash
./scripts/run_single_kimi.sh --rep 1 --replay-from results/single-kimi/<局文件夹> --live-from-day end --out results/single-kimi-resumed
```

**输出**在 `results/<名字>/`：

- `episodes.jsonl`：每局结束时写一行（`rep` 是编号），含成绩（`score`）、花费（`usd`）、停止原因（`stopped`）和各种计数。
- `w39.s0.<模型>.r0.a0/`、`...r1.a0/`、`...r2.a0/`：3 局各自的文件夹，边跑边写。`decisions.jsonl` 是每个动作，`wakes.jsonl.gz` 是每次模型调用，`days.jsonl.gz` 是每天的状态，`memory/` 是 agent 的笔记。

**换别的模型**：照 `agent05/configs/` 或 `agent05solo/configs/` 里的文件写一个配置，在同一个包的 `prices.json` 里加上单价（没有单价会报错），再复制一个脚本改掉配置名。Bedrock 上的其他模型照 `bedrock_*.json` 写：`id` 填 Bedrock 的模型 id 或推理配置 id，模型要支持 Converse 接口和工具调用。

## 只跑模拟器（不用 LLM）

先运行过 `./scripts/check.sh`，再激活它建好的环境：

```bash
source .venv/bin/activate
```

```bash
python3 run_world.py --list
```

```bash
python3 run_world.py --world 39
```

```bash
python3 run_world.py --world 39 --check
```

## 目录

| 路径 | 内容 |
|---|---|
| `scripts/` | 跑 LLM agent 的脚本：每个方式 × 模型一个，外加离线检查 `check.sh` |
| `agent05/`、`agent05solo/` | 两种 agent：`prompts/` 是提示词，`params.json` 是参数，`configs/` 是各模型的配置，`tests/` 是单元测试 |
| `sim05/` | 模拟器本体：需求、考虑集和广告、对手、供应、履约、售后、复购、账本和成绩；`DESIGN.md` 是实现说明；`tests/` 是单元测试 |
| `sim_v04.py` | v0.4 模拟器。`sim05.common` 从它导入共用的随机数、邮资表和固定商品模板，必须和 `sim05/` 放在同一层 |
| `amz_fit_results.json` | 商品价格、重量、密度分布的拟合参数（只有拟合结果，不含任何原始商品数据） |
| `pl_usps_rates.json` | USPS 邮资表 |
| `v04_policy_params.json` | v0.4 规则基线的参数（`sim_v04.py` 需要） |
| `worlds_v05_bank2/` | 12 个世界：`world_<seed>.pkl`，生成日志 `log_<seed>.txt`，`manifest.json`（含被丢弃种子的原因，丢弃的世界文件没有放进来） |
| `worlds_v05_prior/` | 3 个先验世界，规则基线的常数是在它们上面调的 |
| `run_world.py` | 只跑模拟器的入口：跑一个世界、列出世界和策略、和参考结果对比 |
| `v05_landed_cost_examples.py`、`v05_landed_cost_examples_output.txt` | 到岸成本的手算例子和它的输出，`sim05/tests/test_logistics.py` 拿它逐分核对 |
| `accept_v05.py` | 第 14 节验收的完整脚本（831 个作业） |
| `reference/round2/` | 第二轮验收的报告、结果，以及每个世界、每种策略在运行种子 0 下的分数和序列哈希 |
| `docs/` | 规格、设计文档、价位来源，以及外部世界说明、参数来历清单和重要参数清单（中文） |

## `run_world.py` 的用法

上面"只跑模拟器"的三条命令：

- 第一条列出两个世界库里的世界和全部策略名。
- 第二条用规则基线 B0 跑世界 39（运行种子 0），打印计分日 T、成绩、清算净值、是否破产、每年收入。一次完整运行约 1.5–4 分钟，看世界大小和机器负载；早早破产的策略几秒就结束。
- 第三条按验收脚本的设定跑，再和 `reference/round2/` 里的记录比成绩和逐日序列哈希，一致时打印 `MATCH`。

其他常用参数：

- `--policy cheap5`：换策略。`baseline` 是规则基线 B0，`do_nothing` 是什么都不做，其余是第 14 节的简单策略和漏洞探针（`--list` 会列出来）。
- `--seed 1`：换运行种子。世界不变，顾客到达等随机过程换一套。
- `--bank prior --world 906`：跑先验世界。
- `--fixed-T 1000`：指定计分日；`--horizon 600`：只跑 600 天，不接冻结尾段。
- `--shock`：从第 540 天起所有税号的关税加 20 个百分点（验收里的 `+shock` 变体，`swB` 策略就是针对它的）。
- `--json out.json`：把完整结果（逐月收入、损益、广告、库存批次等）写成 JSON。

`--check` 能核对的是参考记录里有的组合：12 个世界 × 运行种子 0 × 42 种策略或变体，共 504 条（`reference/round2/run_seed0_scores.json` 的键）。`+catalogue`、`+h600` 这些变体包装脚本不支持，要用 `accept_v05.py`。

也可以直接调模拟器自己的命令行。`--folder` 必须给（`worlds_v05_bank2` 或 `worlds_v05_prior`）：模拟器的默认世界库是第一轮的 `worlds_v05`，这个仓库里没有。

```bash
python3 -m sim05.run --world 39 --folder worlds_v05_bank2 --policy baseline --seed 0
```

## 12 个世界

规则基线 B0 在运行种子 0 下的成绩（第二轮验收记录，单位美元）：

| 世界 | B0 成绩 | 计分日 T |
|---|---|---|
| 39 | 516,027 | 1,025 |
| 40 | 625,150 | 1,039 |
| 41 | 459,867 | 970 |
| 42 | 420,947 | 1,064 |
| 44 | 116,159 | 933 |
| 49 | 232,493 | 1,006 |
| 52 | 1,199,075 | 937 |
| 53 | 322,338 | 965 |
| 56 | 274,224 | 987 |
| 58 | 57,155 | 915 |
| 61 | 87,545 | 968 |
| 63 | 286,426 | 942 |

成绩 = 第 T + 182 天的清算净值 − 50 万美元启动资金按国债利率复利到同一天。T 在 912–1,095 之间随机抽，agent 事先不知道；第 T 天起规则基线接管 182 天。破产时另扣 0.1 × K0。完整定义见 `docs/world-model-spec.md` 第 10 节。

## 接上自己的 agent

一个策略就是一个有 `act(t, obs)` 方法的对象。模拟器每天收盘后调用它一次，它返回一个 `Action`，第二天开盘时执行。`obs` 里只有公开信息和自己的账，模拟器内部的参数（弹性、对手成本等）不会出现（见 `sim05/interface.py`）。

```python
import sys
sys.path.insert(0, '.')                      # 仓库根目录
from sim05 import world as W, run as RUN
from sim05.interface import Action
from sim05.policies import make_policy


class MyPolicy:
    name = 'mine'

    def __init__(self, world):
        self.b0 = make_policy('baseline', world)    # 例子：从规则基线出发

    def act(self, t, obs) -> Action:
        a = self.b0.act(t, obs)
        # 在这里改 a：定价 a.prices、出价 a.bids、采购 a.purchase_orders、退货 a.return_rule ……
        return a


world = W.load_world(39, folder='worlds_v05_bank2')
res = RUN.run_policy(world, MyPolicy(world), run_seed=0)   # 完整运行约 2 分钟；试代码时加 horizon=60
print(res.score, res.T, res.bankrupt_day)
```

世界文件只能用 `folder=` 指定世界库读（`W.load_world(39)` 不带 folder 会去找不存在的 `worlds_v05`）。

`Action` 的全部字段（上架、定价、运费、承诺时效、广告出价和预算、询价、打样、下单、订舱、批发、3PL、贷款等）和观测的结构都在 `sim05/interface.py`。`sim05/tools.py` 是对外工具（关键词工具、搜索热度、店铺研究等），规格第 17 节。

## 重跑验收

```bash
PYTHONHASHSEED=0 python3 accept_v05.py --list-jobs --procs 9
```

```bash
PYTHONHASHSEED=0 python3 accept_v05.py --procs 9 --budget 43200
```

第一条应打印 831 个作业、世界 [39, 40, 41, 42, 44, 49, 52, 53, 56, 58, 61, 63]。第二条是整轮验收：第二轮实际用了 3 小时 33 分（9 个进程，约 32 进程小时），`--budget 43200` 只是 12 小时的上限。中断后用同一条命令续跑。输出写在仓库根目录（已加进 `.gitignore`），可以和 `reference/round2/` 对比。

## 测试

```bash
python3 -m pytest agent05/tests -q
```

```bash
python3 -m pytest agent05solo/tests -q
```

```bash
python3 -m pytest sim05/tests -q
```

前两套是 agent 的测试（488 和 472 个，各约 1 分钟），不调用真模型。第三套是模拟器的：493 个测试，约 3 分钟。`test_demand.py::test_timing_gate_realistic_category_day` 量的是墙钟时间（单个品类日的中位耗时 ≤ 25 ms），机器忙的时候可能差一点不过，单独重跑即可。

## 注意

- **请用 `git clone` 拿代码，不要改 `sim05/` 和世界文件**。每局前后都会核对它们的哈希，对不上就拒绝开跑或把这局作废。不是 git 仓库时（比如下载的 zip），脚本会自动跳过这项核对。
- **不要改 `sim05/policy_params.json`**。它是冻结的规则基线常数（sha256 前缀 `35f08fcb4056`），验收记录里每条都存了这个哈希。
- 要和参考结果逐位一致，运行时设 `PYTHONHASHSEED=0`（`--check` 会自动设）。
- 第二轮验收的结果：84 行里 49 行通过、24 行不过、6 行只报告；另有 5 行已知局限（R45、R48、R50、R66、R78，只报告、不调）2 过 3 不过。R15 和 R57 是开跑前就预计不过的；24 行不过的分类和原因见 `sim05/DESIGN.md` 的 D158，逐行结果见 `reference/round2/accept_v05_r2_output.txt`。有的世界收入能到每年 1,000 万美元。
- 第一轮的 12 个世界（`worlds_v05`）没有放进来：第二轮换成了新世界库。
- 规格和设计文档里的路径写的是原工作目录的 `checks/…`，对应这个仓库的根目录。只放进了运行和测试需要的文件；文档里引用的其他检查脚本、`econ_whatif*`、`finalize_eplus`、`snapshot_v05r1` 和 `sim05/DESIGN.md` 里的 `/tmp/claude-501/…` 临时证据目录都没有放进来。
- 每个世界文件约 21 MB，整个仓库约 310 MB。推到 GitHub 不会超过单文件 100 MB 的限制，但建议用 Git LFS 管 `*.pkl`。
