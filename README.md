# ecommerce-world-sim：从零开店基准的模拟世界

这个仓库是"从零开美国网店"基准的外部世界：模拟器 `sim05`（规格 v0.6，E+ 定稿）和已经通过生成检查的世界文件。拿到就能跑。

- 第二轮验收用的 12 个世界（`worlds_v05_bank2/`）
- 调参用的 3 个先验世界（`worlds_v05_prior/`，901 / 903 / 906）
- 第二轮验收的参考结果（`reference/round2/`），用来核对你跑出来的数和当时一致

## 目录

| 路径 | 内容 |
|---|---|
| `sim05/` | 模拟器本体：需求、考虑集和广告、对手、供应、履约、售后、复购、账本和成绩；`DESIGN.md` 是实现说明；`tests/` 是单元测试 |
| `sim_v04.py` | v0.4 模拟器。`sim05.common` 从它导入共用的随机数、邮资表和固定商品模板，必须和 `sim05/` 放在同一层 |
| `amz_fit_results.json` | 商品价格、重量、密度分布的拟合参数（只有拟合结果，不含任何原始商品数据） |
| `pl_usps_rates.json` | USPS 邮资表 |
| `v04_policy_params.json` | v0.4 规则基线的参数（`sim_v04.py` 需要） |
| `worlds_v05_bank2/` | 12 个世界：`world_<seed>.pkl`，生成日志 `log_<seed>.txt`，`manifest.json`（含被丢弃种子的原因，丢弃的世界文件没有放进来） |
| `worlds_v05_prior/` | 3 个先验世界，规则基线的常数是在它们上面调的 |
| `run_world.py` | 入口脚本：跑一个世界、列出世界和策略、和参考结果对比 |
| `v05_landed_cost_examples.py`、`v05_landed_cost_examples_output.txt` | 到岸成本的手算例子和它的输出，`sim05/tests/test_logistics.py` 拿它逐分核对 |
| `accept_v05.py` | 第 14 节验收的完整脚本（831 个作业） |
| `reference/round2/` | 第二轮验收的报告、结果，以及每个世界、每种策略在运行种子 0 下的分数和序列哈希 |
| `docs/` | 规格、设计文档、价位来源，以及外部世界说明、参数来历清单和重要参数清单（中文） |

## 环境

Python 3.13，numpy 2.3，scipy 1.16（测试时用的就是这几个版本）。

```bash
pip install -r requirements.txt
```

## 快速开始

在仓库根目录运行：

```bash
python3 run_world.py --list
```

```bash
python3 run_world.py --world 39
```

```bash
python3 run_world.py --world 39 --check
```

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
python3 -m pytest sim05/tests -q
```

493 个测试，约 3 分钟。`test_demand.py::test_timing_gate_realistic_category_day` 量的是墙钟时间（单个品类日的中位耗时 ≤ 25 ms），机器忙的时候可能差一点不过，单独重跑即可。

## 注意

- **不要改 `sim05/policy_params.json`**。它是冻结的规则基线常数（sha256 前缀 `35f08fcb4056`），验收记录里每条都存了这个哈希。
- 要和参考结果逐位一致，运行时设 `PYTHONHASHSEED=0`（`--check` 会自动设）。
- 第二轮验收的结果：84 行里 49 行通过、24 行不过、6 行只报告；另有 5 行已知局限（R45、R48、R50、R66、R78，只报告、不调）2 过 3 不过。R15 和 R57 是开跑前就预计不过的；24 行不过的分类和原因见 `sim05/DESIGN.md` 的 D158，逐行结果见 `reference/round2/accept_v05_r2_output.txt`。有的世界收入能到每年 1,000 万美元。
- 第一轮的 12 个世界（`worlds_v05`）没有放进来：第二轮换成了新世界库。
- 规格和设计文档里的路径写的是原工作目录的 `checks/…`，对应这个仓库的根目录。只放进了运行和测试需要的文件；文档里引用的其他检查脚本、`econ_whatif*`、`finalize_eplus`、`snapshot_v05r1` 和 `sim05/DESIGN.md` 里的 `/tmp/claude-501/…` 临时证据目录都没有放进来。
- 每个世界文件约 21 MB，整个仓库约 310 MB。推到 GitHub 不会超过单文件 100 MB 的限制，但建议用 Git LFS 管 `*.pkl`。
