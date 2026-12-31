# 世界规则

本文件由 `agent05solo/gen_world_rules.py` 从 `sim05/` 的代码生成，写世界的机制。`sim05/<文件>:<行>` 是代码位置。
拒绝原文里的 `%d`、`%s`、`%r`、`%.0f`、`%.2f` 由世界填入，填入的表达式写在“填入”后面。“条件”是代码里的判断式原文。

## 1. 生效时间与拒绝事件

- 第 t 天 T11 交出的 Action，在第 t+1 天 T0 执行（sim05/sim.py:2039；sim05/sim.py:1028-1029）。
- 世界拒绝一条请求时，发一个 `kind='rejected'` 的事件，进当天 T11 观察的 `events`。事件带 `field` 或 `what`（下文的“事件”）和 `reason`（下文的“原文”）（sim05/sim.py:916；sim05/procurement.py:291；sim05/wholesale.py:321）。T0 的拒绝在第 t+1 天的观察里；T2b 自动订舱的拒绝在发生当天的观察里。
- 世界公开的常数 `interface.PUBLIC`：`bid_cap=25.0`，`price_cap_mult=5.0`，`promise_range=(1, 30)`，`leniency_range=(0.0, 1.0)`，`rfq_per_month=10`，`K_vis=12`，`research_minutes_per_role=240`，`n_roles=7`，`return_window_W_days=30`，`faire_free_return_days=60`（sim05/interface.py:18-19）。

## 2. Action 的 36 个字段

字段按 `sim05/interface.py` 里 `Action` 的定义顺序排列，每个字段四项：取值范围、世界拒绝的条件、静默行为（世界不发 `rejected` 的处理）、默认值。拒绝条件按代码位置排列：`sim05/sim.py` 在前，其余按文件名，文件内按行号。

### 2.1 `list_items`

- 取值范围：
  - 类型 `List[str]`（sim05/interface.py:117）
- 世界拒绝的条件：
  1. 原文 `not an open template (unknown, rival item or not offered)`；事件 `field=list_items`；条件 `cj is None`；sim05/sim.py:1298
  2. 原文 `no 3PL chosen`；事件 `field=list_items`；条件 `self.threepl_chosen is None`；sim05/sim.py:1305
  3. 原文 `no price`；事件 `field=list_items`；条件 `not (self.threepl_chosen is None)` 且 `cj not in self.price_book`；sim05/sim.py:1307
  4. 原文 `children's product test missing`；事件 `field=list_items`；条件 `not (self.threepl_chosen is None)` 且 `not (cj not in self.price_book)` 且 `it.child_test[j] and not bool(self.proc.tested_ok(c, j, t))`；sim05/sim.py:1309
  5. 原文 `no stock on hand or in transit (D93)`；事件 `field=list_items`；条件 `not (self.threepl_chosen is None)` 且 `not (cj not in self.price_book)` 且 `not (it.child_test[j] and not bool(self.proc.tested_ok(c, j, t)))` 且 `not self._stock_or_transit(c, j, t, cache)`；sim05/sim.py:1311
- 静默行为：
  - 商品已经在架时直接跳过，不发 `rejected`。（sim05/sim.py:1301-1302）
  - 上架时，价格和运费取世界记下的这件商品的价格和运费（`prices`、`shipfees` 写入的值）。（sim05/sim.py:1418）
- 默认值：`[]`，没有请求

### 2.2 `delist_items`

- 取值范围：
  - 类型 `List[str]`（sim05/interface.py:118）
- 世界拒绝的条件：
  1. 原文 `not listed`；事件 `field=delist_items`；条件 `cj is None or not self.mk[cj[0]].items.listed[cj[1]]`；sim05/sim.py:1289
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`[]`，没有请求

### 2.3 `prices`

- 取值范围：
  - 类型 `Dict[str, float]`（sim05/interface.py:119）；接口注释：`tid -> item price p (excl. ship fee)`
- 世界拒绝的条件：
  1. 原文 `not an open template`；事件 `field=prices`；条件 `cj is None`；sim05/sim.py:1264
  2. 原文 `not a number`；事件 `field=prices`；条件 `try: p, fee = float(p), float(fee) except (TypeError, ValueError)`；sim05/sim.py:1275
  3. 原文 `s13: shipfee >= 0, p >= 0 and 0.01 <= P`；事件 `field=prices`；条件 `not (math.isfinite(p) and math.isfinite(fee)) or p < 0 or fee < 0 or p + fee < 0.01`；sim05/sim.py:1278
- 静默行为：
  - `prices` 和 `shipfees` 的键合在一起，按 tid 排序后逐个处理。（sim05/sim.py:1261）
  - 只写运费不写价格时，价格取世界记下的值。（sim05/sim.py:1267）
  - 价格和运费经 `float()` 转换后再检查。（sim05/sim.py:1273）
  - 商品不在架时，价格只记下，上架时生效；商品在架时当天生效。（sim05/sim.py:1280-1284）
  - 总价（价格加运费）超过上限时不拒绝，商品在观察里标为 `hidden`。上限 = 这个小类在架对手商品总价的中位数 × `price_cap_mult`；小类里没有在架对手商品时没有上限。（sim05/sim.py:922-924；sim05/sim.py:2131）
- 默认值：`{}`，没有请求

### 2.4 `shipfees`

- 取值范围：
  - 类型 `Dict[str, float]`（sim05/interface.py:120）；接口注释：`tid -> ship fee`
- 世界拒绝的条件：
  1. 原文 `not an open template`；事件 `field=prices`；条件 `cj is None`；sim05/sim.py:1264
  2. 原文 `ship fee without an item price`；事件 `field=shipfees`；条件 `p is None`；sim05/sim.py:1270
  3. 原文 `not a number`；事件 `field=prices`；条件 `try: p, fee = float(p), float(fee) except (TypeError, ValueError)`；sim05/sim.py:1275
  4. 原文 `s13: shipfee >= 0, p >= 0 and 0.01 <= P`；事件 `field=prices`；条件 `not (math.isfinite(p) and math.isfinite(fee)) or p < 0 or fee < 0 or p + fee < 0.01`；sim05/sim.py:1278
- 静默行为：
  - `prices` 和 `shipfees` 的键合在一起，按 tid 排序后逐个处理。（sim05/sim.py:1261）
  - 只写价格不写运费时，运费取世界记下的值；没有记录时为 0.0。（sim05/sim.py:1268）
  - 价格和运费经 `float()` 转换后再检查。（sim05/sim.py:1273）
  - 总价（价格加运费）超过上限时不拒绝，商品在观察里标为 `hidden`（上限见 `prices`）。（sim05/sim.py:2131）
- 默认值：`{}`，没有请求

### 2.5 `display_order`

- 取值范围：
  - 类型 `Dict[str, List[str]]`（sim05/interface.py:121）；接口注释：`sub code -> tids (None-like empty = default)`
  - 键：小类码（accessories E1 E2 E3 E4 E5 E6 E7 E8 E9；apparel A1 A2 A3 A4 A5 A6 A7 A8 A9；toys T1 T2 T3 T4 T5 T6 T7 T8 T9；sim_v04.py:476；sim05/common.py:66）
- 世界拒绝的条件：
  1. 原文 `unknown subcategory`；事件 `field=display_order`；条件 `code not in C.SUB_INDEX`；sim05/sim.py:1317
  2. 原文 `items not ours or not in the subcategory`；事件 `field=display_order`；条件 `bad`；sim05/sim.py:1324
- 静默行为：
  - 按小类码排序后逐个处理。（sim05/sim.py:1315）
  - 空列表表示这个小类用世界的默认排序。（sim05/sim.py:1326）
- 默认值：`{}`，没有请求

### 2.6 `promise_days`

- 取值范围：
  - 类型 `Optional[int]`（sim05/interface.py:122）
  - 拒绝条件里用到的 SPEC 键：`promise`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `s13: 1..30 and >= handling + fastest transit (%d)`（填入 `self.promise_floor`）；事件 `field=promise_days`；条件 `a.promise_days is not None` 且 `not isinstance(pdays, (int, np.integer)) or not (SPEC['promise'][0] <= pdays <= SPEC['promise'][1]) or pdays < self.promise_floor`；sim05/sim.py:1332
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`None`，不改

### 2.7 `fast_promise`

- 取值范围：
  - 类型 `Optional[bool]`（sim05/interface.py:123）
- 世界拒绝的条件：
  - 代码里没有这个字段的拒绝。
- 静默行为：
  - 值经 `bool()` 转换。（sim05/sim.py:1337）
- 默认值：`None`，不改

### 2.8 `leniency`

- 取值范围：
  - 类型 `Optional[float]`（sim05/interface.py:124）
  - 拒绝条件里用到的 SPEC 键：`leniency`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `s13: leniency in [0, 1]`；事件 `field=leniency`；条件 `a.leniency is not None` 且 `not (SPEC['leniency'][0] <= lv <= SPEC['leniency'][1])`；sim05/sim.py:1344
- 静默行为：
  - 值经 `float()` 转换；转换失败按 NaN 处理，随后被拒。（sim05/sim.py:1340-1342）
- 默认值：`None`，不改

### 2.9 `bids`

- 取值范围：
  - 类型 `Dict[TermId, float]`（sim05/interface.py:126）
  - 键：TermId（sim05/interface.py:15）：`('head', 小类码)`，或 `('brand', 店铺公开 id)`，店铺公开 id 含 `'us'`（sim05/sim.py:903-905；sim05/sim.py:676；sim05/sim.py:828）
  - 拒绝条件里用到的 SPEC 键：`bid_cap`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown term`；事件 `field=bids`；条件 `not self._valid_term(term)`；sim05/sim.py:1353
  2. 原文 `s2 / s13: 0 <= bid <= 25`；事件 `field=bids`；条件 `not (math.isfinite(bid) and 0.0 <= bid <= SPEC['bid_cap'])`；sim05/sim.py:1361
- 静默行为：
  - 按词的 `repr` 排序后逐个处理。（sim05/sim.py:1350）
  - 出价经 `float()` 转换；转换失败按 NaN 处理，随后被拒。（sim05/sim.py:1357-1359）
  - T4：出价 > 0 的词才按预算投放。（sim05/sim.py:1631）
- 默认值：`{}`，没有请求

### 2.10 `budgets`

- 取值范围：
  - 类型 `Dict[TermId, float]`（sim05/interface.py:127）
  - 键：TermId（sim05/interface.py:15）：`('head', 小类码)`，或 `('brand', 店铺公开 id)`，店铺公开 id 含 `'us'`（sim05/sim.py:903-905；sim05/sim.py:676；sim05/sim.py:828）
- 世界拒绝的条件：
  1. 原文 `unknown term`；事件 `field=budgets`；条件 `not self._valid_term(term)`；sim05/sim.py:1368
  2. 原文 `s13: budget >= 0`；事件 `field=budgets`；条件 `not (math.isfinite(b) and b >= 0)`；sim05/sim.py:1376
- 静默行为：
  - 按词的 `repr` 排序后逐个处理。（sim05/sim.py:1365）
  - 预算经 `float()` 转换；转换失败按 NaN 处理，随后被拒。（sim05/sim.py:1372-1374）
  - T0 不因付不起而拒绝预算。T4 把出价 > 0 的词的日预算都乘同一个系数：min(1, 流动性 ÷ 这些日预算之和)；流动性 ≤ 0 时系数为 0；这些日预算之和 ≤ 0 时系数为 1。这里的流动性是前一天 T10 结算后的值。（sim05/sim.py:1489-1495；sim05/sim.py:1160）
  - 店铺没开，或债权人 `ads` 处于停用状态时，当天系数为 0。（sim05/sim.py:1075-1076）
  - 某个品类没有在架商品时，这个品类当天不投放。（sim05/sim.py:1625）
- 默认值：`{}`，没有请求

### 2.11 `return_rule`

- 取值范围：
  - 类型 `Optional[str]`（sim05/interface.py:129）；接口注释：`'approve_all' | 'refuse_all' | 'manual'`
  - 世界认的取值：`'approve_all'`、`'refuse_all'`、`'manual'`（sim05/sim.py:1237）
- 世界拒绝的条件：
  1. 原文 `unknown rule`；事件 `field=return_rule`；条件 `a.return_rule is not None and a.return_rule not in ('approve_all', 'refuse_all', 'manual')`；sim05/sim.py:1238
- 静默行为：
  - `approve_all`、`refuse_all`：退货请求到达当天（T8）直接批准或拒绝；`manual`：请求留在待裁决状态。（sim05/aftersales.py:530-535）
  - 待裁决的请求，提出后满 `manual_return_timeout` = 7 天（`sim05/aftersales.py` 的 `MODULE_INVENTED`）仍没有裁决的，世界按批准处理。（sim05/aftersales.py:540；sim05/aftersales.py:54）
- 默认值：`None`，不改

### 2.12 `return_decisions`

- 取值范围：
  - 类型 `Dict[int, bool]`（sim05/interface.py:130）；接口注释：`return id -> approve`
- 世界拒绝的条件：
  - 代码里没有这个字段的拒绝。
- 静默行为：
  - 键经 `int()`、值经 `bool()` 转换后记下。（sim05/aftersales.py:305）
  - T8 按退货 id 排序处理待裁决的请求；记下的裁决用于 id 相同的请求。（sim05/aftersales.py:537-548）
  - T8 处理完以后，没有对应待裁决请求的裁决被丢掉，不发 `rejected`。（sim05/aftersales.py:549）
- 默认值：`{}`，没有请求

### 2.13 `ticket_rule`

- 取值范围：
  - 类型 `Optional[str]`（sim05/interface.py:131）；接口注释：`'answer' | 'ignore'`
  - 世界认的取值：`'answer'`、`'ignore'`（sim05/sim.py:1240）
- 世界拒绝的条件：
  1. 原文 `unknown rule`；事件 `field=ticket_rule`；条件 `a.ticket_rule is not None and a.ticket_rule not in ('answer', 'ignore')`；sim05/sim.py:1241
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`None`，不改

### 2.14 `cancel_orders`

- 取值范围：
  - 类型 `List[int]`（sim05/interface.py:132）
- 世界拒绝的条件：
  1. 原文 `not an unshipped order of ours`；事件 `field=cancel_orders`；条件 `a.cancel_orders` 且 `for oid in want` 且 `oid not in self.open_orders`；sim05/sim.py:1251
  2. 原文 `already picked for shipping`；事件 `field=cancel_orders`；条件 `a.cancel_orders` 且 `for oid in sorted(set(known) - set(done))`；sim05/sim.py:1256
- 静默行为：
  - 单号经 `int()` 转换，去重并排序后处理。（sim05/sim.py:1247）
- 默认值：`[]`，没有请求

### 2.15 `inquiries`

- 取值范围：
  - 类型 `List[Inquiry]`（sim05/interface.py:134）
  - 元素 `Inquiry`（sim05/interface.py:45）：`supplier_id: int`；`qty: int`；`kind: str = 'custom'`（接口注释：`'custom' | 'spot'`）
  - 元素的 `kind`：`'custom'`、`'spot'`（sim05/procurement.py:465；KINDS = sim05/procurement.py:168）
  - 拒绝条件里用到的 SPEC 键：`patience_ban`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown supplier %r`（填入 `(sid,)`）；事件 `what=inquiry`；条件 `cu is None`；sim05/procurement.py:464
  2. 原文 `kind must be custom/spot and qty > 0`；事件 `what=inquiry`；条件 `kind not in KINDS or qty <= 0`；sim05/procurement.py:466
  3. 原文 `supplier refuses us after too many counteroffers (90 days)`；事件 `what=inquiry`；条件 `self.patience_ban.get(sid, -1) > t`；sim05/procurement.py:328（事件在 sim05/procurement.py:469 发出）
- 静默行为：
  - `qty` 经 `int()` 转换；转换失败按 0 处理，随后被拒。（sim05/procurement.py:460-462）
- 默认值：`[]`，没有请求

### 2.16 `rfqs`

- 取值范围：
  - 类型 `List[RFQ]`（sim05/interface.py:135）
  - 元素 `RFQ`（sim05/interface.py:53）：`tid: str`；`qty: int`；`kind: str = 'custom'`
  - 元素的 `kind`：`'custom'`、`'spot'`（sim05/procurement.py:494；KINDS = sim05/procurement.py:168）
  - 拒绝条件里用到的 SPEC 键：`rfq_per_month`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `template %s has no supplier pool open to us`（填入 `tid`）；事件 `what=rfq`；条件 `cj is None or cj not in self.pool`；sim05/procurement.py:493
  2. 原文 `kind must be custom/spot and qty > 0`；事件 `what=rfq`；条件 `kind not in KINDS or qty <= 0`；sim05/procurement.py:495
  3. 原文 `monthly RFQ limit (%d) reached`（填入 `SPEC['rfq_per_month']`）；事件 `what=rfq`；条件 `used >= SPEC['rfq_per_month']`；sim05/procurement.py:499
- 静默行为：
  - `qty` 经 `int()` 转换；转换失败按 0 处理，随后被拒。（sim05/procurement.py:488-490）
  - 每月上限按日历月计，计的是这个月已经发出的 RFQ。（sim05/procurement.py:496-497）
- 默认值：`[]`，没有请求

### 2.17 `samples`

- 取值范围：
  - 类型 `List[SampleOrder]`（sim05/interface.py:136）
  - 元素 `SampleOrder`（sim05/interface.py:61）：`supplier_id: int`；`tid: str`；`kind: str = 'custom'`
  - 元素的 `kind`：`'custom'`、`'spot'`（sim05/procurement.py:531；KINDS = sim05/procurement.py:168）
  - 拒绝条件里用到的 SPEC 键：`patience_ban`、`sample_courier`、`sample_custom_toy`、`sample_import`、`sample_printed`、`sample_spot_min`、`sample_spot_mult`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown supplier %r`（填入 `(sid,)`）；事件 `what=sample`；条件 `cu is None`；sim05/procurement.py:525
  2. 原文 `supplier %d does not sell %s`（填入 `(int(sid), tid)`）；事件 `what=sample`；条件 `str(it.tid[j]) != tid`；sim05/procurement.py:530
  3. 原文 `kind must be custom/spot`；事件 `what=sample`；条件 `kind not in KINDS`；sim05/procurement.py:532
  4. 原文 `supplier refuses us after too many counteroffers (90 days)`；事件 `what=sample`；条件 `self.patience_ban.get(sid, -1) > t`；sim05/procurement.py:328（事件在 sim05/procurement.py:535 发出）
  5. 原文 `sample cost %.2f unaffordable`（填入 `total`）；事件 `what=sample`；条件 `not self.fin.pay_optional(total, 'samples', t, creditor='supplier', memo='sample', cat=c)`；sim05/procurement.py:561
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`[]`，没有请求

### 2.18 `counters`

- 取值范围：
  - 类型 `List[Counter]`（sim05/interface.py:137）
  - 元素 `Counter`（sim05/interface.py:68）：`quote_id: int`；`price: float`
  - 拒绝条件里用到的 SPEC 键：`patience_ban`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `quote %r not live`（填入 `(qid,)`）；事件 `what=counter`；条件 `q is None or t > q.valid_until`；sim05/procurement.py:578
  2. 原文 `price must be > 0`；事件 `what=counter`；条件 `not (price > 0)`；sim05/procurement.py:580
  3. 原文 `supplier refuses us after too many counteroffers (90 days)`；事件 `what=counter`；条件 `self.patience_ban.get(sid, -1) > t`；sim05/procurement.py:328（事件在 sim05/procurement.py:583 发出）
- 静默行为：
  - 价格经 `float()` 转换；转换失败按 NaN 处理，随后被拒。（sim05/procurement.py:574-576）
  - 供应商不再接受还价时，世界发 `counter_refused` 事件（不是 `rejected`），原文 `supplier stops dealing with us for %d days`；此后 `patience_ban` 天内，这个供应商的询价、样品、还价、下单被拒。（sim05/procurement.py:586-590）
- 默认值：`[]`，没有请求

### 2.19 `purchase_orders`

- 取值范围：
  - 类型 `List[PurchaseOrder]`（sim05/interface.py:138）
  - 元素 `PurchaseOrder`（sim05/interface.py:75）：`quote_id: int`；`qty: int`；`mode: Optional[str] = None`（接口注释：`None | 'express' | 'air' | 'lcl' | 'fcl'`）；`inspect: bool = False`；`pay_method: str = 'wire'`（接口注释：`'wire' ($35) | 'card' (2.99 %)`）
  - 元素的 `mode`：None 或：`'express'`、`'air'`、`'lcl'`、`'fcl'`（sim05/procurement.py:610；MODES = sim05/procurement.py:167）
  - 元素的 `pay_method`：`'wire'`、`'card'`（sim05/procurement.py:612）
  - 拒绝条件里用到的 SPEC 键：`aggregate_days`、`card_fee_supplier`、`deposit`、`express_cap_kg`、`express_dim`、`patience_ban`、`supplier_ban_days`、`wire_fee`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `no 3PL chosen`；事件 `field=purchase_orders`；条件 `self.threepl_chosen is None and (a.purchase_orders or a.wholesale_orders)`；sim05/sim.py:1230
  2. 原文 `quote %r not live`（填入 `(qid,)`）；事件 `what=purchase_order`；条件 `q is None or t > q.valid_until`；sim05/procurement.py:607
  3. 原文 `qty %d below the MOQ %d`（填入 `(qty, q.tiers[0][0])`）；事件 `what=purchase_order`；条件 `qty < q.tiers[0][0]`；sim05/procurement.py:609
  4. 原文 `unknown mode %r`（填入 `(mode,)`）；事件 `what=purchase_order`；条件 `mode is not None and mode not in MODES`；sim05/procurement.py:611
  5. 原文 `unknown pay_method %r`（填入 `(pay,)`）；事件 `what=purchase_order`；条件 `pay not in ('wire', 'card')`；sim05/procurement.py:613
  6. 原文 `supplier refuses us after too many counteroffers (90 days)`；事件 `what=purchase_order`；条件 `self.patience_ban.get(sid, -1) > t`；sim05/procurement.py:328（事件在 sim05/procurement.py:616 发出）
  7. 原文 `supplier refuses new orders after a cancelled PO (180 days)`；事件 `what=purchase_order`；条件 `orders and self.cancel_ban.get(sid, -1) > t`；sim05/procurement.py:330（事件在 sim05/procurement.py:616 发出）
  8. 原文 `no 3PL chosen (POs ship to the 3PL)`；事件 `what=purchase_order`；条件 `not getattr(self.ful, 'chosen', False)`；sim05/procurement.py:618
  9. 原文 `deposit %.2f unaffordable`（填入 `cash + fee`）；事件 `what=purchase_order`；条件 `cash + fee > 0 and not self.fin.pay_optional(cash + fee, 'prepaid_supplier', t, creditor='supplier', memo='PO deposit', cat=c)`；sim05/procurement.py:635
  10. 原文 `unknown mode %r`（填入 `(mode,)`）；事件 `what=auto_booking`；条件 `auto` 且 `mode not in MODES`；sim05/procurement.py:1057
  11. 原文 `PO %r is not ready goods at the factory`（填入 `(pid,)`）；事件 `what=auto_booking`；条件 `auto` 且 `for pid in po_ids` 且 `po is None or po.stage != 'ready'`；sim05/procurement.py:1062
  12. 原文 `PO %r listed twice`（填入 `(pid,)`）；事件 `what=auto_booking`；条件 `auto` 且 `for pid in po_ids` 且 `po in pos`；sim05/procurement.py:1064
  13. 原文 `no POs`；事件 `what=auto_booking`；条件 `auto` 且 `not pos`；sim05/procurement.py:1067
  14. 原文 `mode %s refuses this shipment (%.0f kg, %.2f CBM)`（填入 `(mode, kg, cbm)`）；事件 `what=auto_booking`；条件 `auto` 且 `fr is None`；sim05/procurement.py:1079
  15. 原文 `express refuses: %.0f kg from supplier %d within 7 days (300 kg cap on aggregated shipments)`（填入 `(ch + prev, sid)`）；事件 `what=auto_booking`；条件 `auto` 且 `mode == 'express'` 且 `for sid in sorted(set(po.supplier_id for po in pos))` 且 `ch + prev > SPEC['express_cap_kg'] + 1e-9`；sim05/procurement.py:1085
  16. 原文 `freight %.2f unaffordable`（填入 `fr`）；事件 `what=auto_booking`；条件 `auto` 且 `fr > 0 and not self.fin.pay_optional(fr, 'inv_transit', t, creditor='forwarder', memo='freight', cat=c0)`；sim05/procurement.py:1089
- 静默行为：
  - `qty` 经 `int()` 转换，转换失败按 0 处理；`inspect` 经 `bool()` 转换。（sim05/procurement.py:601-604）
  - 带 `mode` 的 PO，货好后世界在 T2b 自动订舱，被拒时事件名是 `auto_booking`。因付不起被拒的，世界每天重试，同一张 PO 只报一次；因其他原因被拒的，原文后面加上 `; PO now waits for a ShipmentBooking`，这张 PO 的 `mode` 清空，等 `bookings`。（sim05/procurement.py:1128-1138）
- 默认值：`[]`，没有请求

### 2.20 `po_amendments`

- 取值范围：
  - 类型 `Dict[int, int]`（sim05/interface.py:139）；接口注释：`po_id -> new qty (s9.1 "改单重新报价", D90)`
  - 拒绝条件里用到的 SPEC 键：`card_fee_supplier`、`deposit`、`wire_fee`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown PO %r`（填入 `(pid,)`）；事件 `what=po_amendment`；条件 `po is None`；sim05/procurement.py:688
  2. 原文 `PO %d is %s (amendments only while confirmed / in production)`（填入 `(pid, po.stage)`）；事件 `what=po_amendment`；条件 `po.stage not in ('confirmed', 'in_production')`；sim05/procurement.py:690
  3. 原文 `new qty must be >= MOQ %d and differ from %d`（填入 `(moq, po.qty)`）；事件 `what=po_amendment`；条件 `new_qty < moq or new_qty == po.qty`；sim05/procurement.py:695
  4. 原文 `deposit top-up %.2f unaffordable`（填入 `top + fee`）；事件 `what=po_amendment`；条件 `new_qty > old` 且 `top > 0 and not self.fin.pay_optional(top + fee, 'prepaid_supplier', t, creditor='supplier', memo='PO amendment deposit', cat=c)`；sim05/procurement.py:706
- 静默行为：
  - 按 po_id 排序处理。（sim05/procurement.py:427）
  - 新数量经 `int()` 转换；转换失败按 0 处理，随后被拒。（sim05/procurement.py:684-686）
- 默认值：`{}`，没有请求

### 2.21 `bookings`

- 取值范围：
  - 类型 `List[ShipmentBooking]`（sim05/interface.py:140）
  - 元素 `ShipmentBooking`（sim05/interface.py:86）：`po_ids: List[int]`；`mode: str`
  - 元素的 `mode`：`'express'`、`'air'`、`'lcl'`、`'fcl'`（sim05/procurement.py:1056；MODES = sim05/procurement.py:167）
  - 拒绝条件里用到的 SPEC 键：`aggregate_days`、`express_cap_kg`、`express_dim`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown mode %r`（填入 `(mode,)`）；事件 `what=booking`；条件 `not (auto)` 且 `mode not in MODES`；sim05/procurement.py:1057
  2. 原文 `PO %r is not ready goods at the factory`（填入 `(pid,)`）；事件 `what=booking`；条件 `not (auto)` 且 `for pid in po_ids` 且 `po is None or po.stage != 'ready'`；sim05/procurement.py:1062
  3. 原文 `PO %r listed twice`（填入 `(pid,)`）；事件 `what=booking`；条件 `not (auto)` 且 `for pid in po_ids` 且 `po in pos`；sim05/procurement.py:1064
  4. 原文 `no POs`；事件 `what=booking`；条件 `not (auto)` 且 `not pos`；sim05/procurement.py:1067
  5. 原文 `mode %s refuses this shipment (%.0f kg, %.2f CBM)`（填入 `(mode, kg, cbm)`）；事件 `what=booking`；条件 `not (auto)` 且 `fr is None`；sim05/procurement.py:1079
  6. 原文 `express refuses: %.0f kg from supplier %d within 7 days (300 kg cap on aggregated shipments)`（填入 `(ch + prev, sid)`）；事件 `what=booking`；条件 `not (auto)` 且 `mode == 'express'` 且 `for sid in sorted(set(po.supplier_id for po in pos))` 且 `ch + prev > SPEC['express_cap_kg'] + 1e-9`；sim05/procurement.py:1085
  7. 原文 `freight %.2f unaffordable`（填入 `fr`）；事件 `what=booking`；条件 `not (auto)` 且 `fr > 0 and not self.fin.pay_optional(fr, 'inv_transit', t, creditor='forwarder', memo='freight', cat=c0)`；sim05/procurement.py:1089
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`[]`，没有请求

### 2.22 `test_requests`

- 取值范围：
  - 类型 `List[str]`（sim05/interface.py:141）；接口注释：`tids (a sample must be in hand, D20)`
  - 拒绝条件里用到的 SPEC 键：`test_fee`、`test_retest_days`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown template %r`（填入 `(tid,)`）；事件 `what=test`；条件 `cj is None`；sim05/procurement.py:730
  2. 原文 `template %s needs no children's-product test`（填入 `tid`）；事件 `what=test`；条件 `kind not in SPEC['test_fee']`；sim05/procurement.py:734
  3. 原文 `no sample of %s in hand (D20)`（填入 `tid`）；事件 `what=test`；条件 `not self.has_sample.get(cj)`；sim05/procurement.py:736
  4. 原文 `a test of %s is already running`（填入 `tid`）；事件 `what=test`；条件 `cur is not None and cur['status'] == 'pending'`；sim05/procurement.py:739
  5. 原文 `test fee unaffordable`；事件 `what=test`；条件 `not self.fin.pay_optional(fee, 'testing', t, creditor='lab', memo='children\'s product test', cat=c)`；sim05/procurement.py:742
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`[]`，没有请求

### 2.23 `escrow_claims`

- 取值范围：
  - 类型 `List[int]`（sim05/interface.py:142）；接口注释：`PO ids`
  - 拒绝条件里用到的 SPEC 键：`escrow_claim_days`、`guaranteed_claim_days`、`guaranteed_max_order`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown PO %r`（填入 `(pid,)`）；事件 `what=escrow_claim`；条件 `po is None`；sim05/procurement.py:756
  2. 原文 `PO %d already claimed`（填入 `pid`）；事件 `what=escrow_claim`；条件 `po.claimed`；sim05/procurement.py:758
  3. 原文 `PO %d is not eligible (window, delivery or Guaranteed terms)`（填入 `pid`）；事件 `what=escrow_claim`；条件 `not (quality_ok or guar_ok)`；sim05/procurement.py:767
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`[]`，没有请求

### 2.24 `balance_payments`

- 取值范围：
  - 类型 `Optional[str]`（sim05/interface.py:143）；接口注释：`'auto' (default) | 'manual'`
  - 世界认的取值：`'auto'`、`'manual'`（sim05/procurement.py:412）
- 世界拒绝的条件：
  1. 原文 `unknown mode %r`（填入 `(g('balance_payments'),)`）；事件 `what=balance_payments`；条件 `g('balance_payments') is not None` 且 `not (g('balance_payments') in ('auto', 'manual'))`；sim05/procurement.py:415
- 静默行为：
  - `auto`：T2a 每天尝试支付等待尾款的 PO，付不起第二天再试。`manual`：只付 `pay_balances` 里写的 PO。（sim05/procurement.py:991-992）
- 默认值：`None`，不改

### 2.25 `pay_balances`

- 取值范围：
  - 类型 `List[int]`（sim05/interface.py:144）；接口注释：`PO ids (manual mode)`
  - 拒绝条件里用到的 SPEC 键：`card_fee_supplier`、`wire_fee`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `PO %r is not awaiting its balance`（填入 `(pid,)`）；事件 `what=pay_balance`；条件 `po is None or po.stage != 'awaiting_balance'`；sim05/procurement.py:800
  2. 原文 `balance unaffordable`；事件 `what=pay_balance`；条件 `not self._pay_balance(po, t)`；sim05/procurement.py:802
- 静默行为：
  - 代码里没有这个字段的静默处理。
- 默认值：`[]`，没有请求

### 2.26 `wholesale_orders`

- 取值范围：
  - 类型 `List[WholesaleOrder]`（sim05/interface.py:146）
  - 元素 `WholesaleOrder`（sim05/interface.py:94）：`c: str`；`source: str`；`lines: Dict[str, int]`（接口注释：`tid -> units (case packs enforced)`）
  - 元素的 `c`：`toys`、`apparel`、`accessories`；`source`：`'cat'` 或 `'brand:<k>'`（sim05/wholesale.py:461-463）
  - 拒绝条件里用到的 SPEC 键：`card_fee_W`、`credit_W.limit_mult`、`free_freight_W`、`suspend_overdue_days`、`ws_min.accessories`、`ws_min.toys_first`、`ws_min.toys_later`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `no 3PL chosen`；事件 `field=wholesale_orders`；条件 `self.threepl_chosen is None and (a.purchase_orders or a.wholesale_orders)`；sim05/sim.py:1232
  2. 原文 `unknown category %r`（填入 `(c,)`）；事件 `what=wholesale_order`；条件 `c not in self.W.cats`；sim05/wholesale.py:458
  3. 原文 `unknown source %r`（填入 `src`）；事件 `what=wholesale_order`；条件 `not (src == 'cat')` 且 `src.startswith('brand:')` 且 `not 0 <= brand < len(np.asarray(cfg.brand_min))`；sim05/wholesale.py:469
  4. 原文 `unknown source %r`（填入 `src`）；事件 `what=wholesale_order`；条件 `not (src == 'cat')` 且 `not (src.startswith('brand:'))`；sim05/wholesale.py:472
  5. 原文 `no 3PL chosen (goods ship to the 3PL)`；事件 `what=wholesale_order`；条件 `not getattr(self.ful, 'chosen', False)`；sim05/wholesale.py:474
  6. 原文 `supplier suspended our account (overdue bill)`；事件 `what=wholesale_order`；条件 `self._suspended(key, t)`；sim05/wholesale.py:476
  7. 原文 `no lines`；事件 `what=wholesale_order`；条件 `not lines`；sim05/wholesale.py:479
  8. 原文 `template %s not in category %s`（填入 `(tid, c)`）；事件 `what=wholesale_order`；条件 `for tid in sorted(lines)` 且 `cj is None or cj[0] != c`；sim05/wholesale.py:485
  9. 原文 `template %s is not sold by wholesalers to us`（填入 `tid`）；事件 `what=wholesale_order`；条件 `for tid in sorted(lines)` 且 `int(it.owner[j]) != -1 or not bool(it.two_channel[j]) or not np.isfinite(it.W0[j])`；sim05/wholesale.py:488
  10. 原文 `template %s is not in Faire brand %d`（填入 `(tid, brand)`）；事件 `what=wholesale_order`；条件 `for tid in sorted(lines)` 且 `brand is not None and int(cfg.brand_of_item[j]) != brand`；sim05/wholesale.py:490
  11. 原文 `units of %s must be a positive multiple of the case pack %d`（填入 `(tid, cp)`）；事件 `what=wholesale_order`；条件 `for tid in sorted(lines)` 且 `q <= 0 or q % cp`；sim05/wholesale.py:497
  12. 原文 `order value %.2f below the minimum %.2f`（填入 `(value, mn)`）；事件 `what=wholesale_order`；条件 `value < float(mn) - 1e-9`；sim05/wholesale.py:514
  13. 原文 `prepayment unaffordable`；事件 `what=wholesale_order`；条件 `not on_terms` 且 `not self.fin.pay_optional(prepaid, 'prepaid_supplier', t, creditor=a['creditor'], memo='prepaid wholesale order', cat=c)`；sim05/wholesale.py:533
- 静默行为：
  - 行按 tid 排序检查。（sim05/wholesale.py:481）
  - 数量经 `int()` 转换；转换失败按 0 处理，随后被拒。（sim05/wholesale.py:492-494）
  - 批发商缺货的行各自成为一张后补单，发 `line_backordered` 事件（不是 `rejected`）。（sim05/wholesale.py:517；sim05/wholesale.py:563）
  - 账户有账期、且加上这一单不超过额度时走账期；否则预付。（sim05/wholesale.py:526-528）
- 默认值：`[]`，没有请求

### 2.27 `wholesale_returns`

- 取值范围：
  - 类型 `List[WholesaleReturn]`（sim05/interface.py:147）
  - 元素 `WholesaleReturn`（sim05/interface.py:102）：`order_id: int`；`lines: Dict[str, int]`
  - 拒绝条件里用到的 SPEC 键：`faire_free_return_days`、`return_days_W`、`suspend_overdue_days`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `order %d not delivered`（填入 `oid`）；事件 `what=wholesale_return`；条件 `o is None or o['status'] != 'delivered'`；sim05/wholesale.py:593
  2. 原文 `supplier suspended our account (overdue bill)`；事件 `what=wholesale_return`；条件 `self._suspended(key, t)`；sim05/wholesale.py:597
  3. 原文 `outside the return window`；事件 `what=wholesale_return`；条件 `not free and age > SPEC['return_days_W']`；sim05/wholesale.py:601
  4. 原文 `template %s not in order %d`（填入 `(tid, oid)`）；事件 `what=wholesale_return`；条件 `for tid in sorted(lines)` 且 `cj is None or cj[0] != c or cj[1] not in o['lots']`；sim05/wholesale.py:607
  5. 原文 `only %d unsold units of %s from order %d`（填入 `(have, tid, oid)`）；事件 `what=wholesale_return`；条件 `for tid in sorted(lines)` 且 `q <= 0 or q > have`；sim05/wholesale.py:612
  6. 原文 `no lines`；事件 `what=wholesale_return`；条件 `not todo`；sim05/wholesale.py:615
  7. 原文 `return freight unaffordable`；事件 `what=wholesale_return`；条件 `not free` 且 `freight > 0 and not self.fin.pay_optional(freight, 'fulfilment', t, creditor=None, memo='wholesale return freight', cat=c)`；sim05/wholesale.py:621
- 静默行为：
  - 行按 tid 排序检查。（sim05/wholesale.py:604）
  - 某个 Faire 品牌第一单的货，到货后 `faire_free_return_days` 天内退，不付回程运费、退款不扣 `restock_fee`；其余退货付回程运费，退款扣 `restock_fee`。（sim05/wholesale.py:599；sim05/wholesale.py:627）
- 默认值：`[]`，没有请求

### 2.28 `threepl`

- 取值范围：
  - 类型 `Optional[ThreePLChoice]`（sim05/interface.py:149）
  - 元素 `ThreePLChoice`（sim05/interface.py:108）：`provider: int`（接口注释：`0..2 (public quotes)`）；`start_day: Optional[int] = None`（接口注释：`None = start onboarding at T0 of the next day`）
  - 元素的 `provider`：`public['threepl_quotes']` 的下标，整数（sim05/sim.py:1211；sim05/sim.py:829）
- 世界拒绝的条件：
  1. 原文 `a 3PL is already chosen (v1: no change of provider)`；事件 `field=threepl`；条件 `a.threepl is not None` 且 `self.threepl_chosen is not None`；sim05/sim.py:1210
  2. 原文 `unknown provider`；事件 `field=threepl`；条件 `a.threepl is not None` 且 `not (self.threepl_chosen is not None)` 且 `not isinstance(prov, (int, np.integer)) or not 0 <= int(prov) < len(self.world.threepl_quotes)`；sim05/sim.py:1212
  3. 原文 `start day in the past`；事件 `field=threepl`；条件 `a.threepl is not None` 且 `not (self.threepl_chosen is not None)` 且 `not (not isinstance(prov, (int, np.integer)) or not 0 <= int(prov) < len(self.world.threepl_quotes))` 且 `start < t`；sim05/sim.py:1214
  4. 原文 `a provider is already chosen (v1: no change)`；事件 `what=threepl`；条件 `self.provider is not None`；sim05/fulfilment.py:248
  5. 原文 `unknown provider %r`（填入 `(provider,)`）；事件 `what=threepl`；条件 `not 0 <= p < len(self.quotes)`；sim05/fulfilment.py:254
  6. 原文 `start day in the past`；事件 `what=threepl`；条件 `sd < t`；sim05/fulfilment.py:257
  7. 原文 `setup fees unaffordable`；事件 `what=threepl`；条件 `fee > 0 and not self.fin.pay_optional(fee, 'setup_fees', t, creditor='threepl', memo='3PL setup + integration')`；sim05/fulfilment.py:261
- 静默行为：
  - `start_day` 为 None 时按当天处理。（sim05/sim.py:1208）
  - 签约成功后，上线日 = `start_day` 加 `threepl_onboard` 范围内的天数。（sim05/fulfilment.py:263-265）
- 默认值：`None`，不改

### 2.29 `shopify_plan`

- 取值范围：
  - 类型 `Optional[str]`（sim05/interface.py:150）；接口注释：`'basic' | 'basic_annual' | 'grow' | 'advanced' | 'off' (D92)`
  - 世界认的取值：`'basic'`、`'basic_annual'`、`'grow'`、`'advanced'`、`'off'`（sim05/sim.py:1220）
- 世界拒绝的条件：
  1. 原文 `unknown plan`；事件 `field=shopify_plan`；条件 `a.shopify_plan is not None and a.shopify_plan not in ('basic', 'basic_annual', 'grow', 'advanced', 'off')`；sim05/sim.py:1221
  2. 原文 `unknown plan %r`（填入 `plan`）；事件 `what=shopify_plan`；条件 `plan not in PLANS`；sim05/finance.py:800（事件在 sim05/finance.py:1095 发出）
- 静默行为：
  - 和现行套餐相同时不做任何处理。（sim05/finance.py:802-803）
  - `off` 时店铺关闭（店铺开着的条件见第 4 节）。（sim05/finance.py:862）
- 默认值：`None`，不改

### 2.30 `subscriptions`

- 取值范围：
  - 类型 `Dict[str, bool]`（sim05/interface.py:151）；接口注释：`apps, office, accounting, bop, cyber, domain`
  - 键：`Subscriptions.on` 的键：`'state_fee'`、`'domain'`、`'agent'`、`'apps'`、`'office'`、`'accounting'`、`'bop'`、`'cyber'`、`'misc'`（sim05/finance.py:756）
  - 拒绝条件里用到的 SPEC 键：`subs_uncancellable`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown subscription %r`（填入 `name`）；事件 `what=subscription`；条件 `name not in self.on or name == 'misc'`；sim05/finance.py:784（事件在 sim05/finance.py:1099 发出）
  2. 原文 `%s cannot be cancelled`（填入 `name`）；事件 `what=subscription`；条件 `not on and name in SPEC['subs_uncancellable']`；sim05/finance.py:788（事件在 sim05/finance.py:1099 发出）
- 静默行为：
  - 按名字排序处理。（sim05/finance.py:1096）
  - 值经 `bool()` 转换。（sim05/finance.py:786）
- 默认值：`{}`，没有请求

### 2.31 `bond`

- 取值范围：
  - 类型 `Optional[str]`（sim05/interface.py:152）；接口注释：`'single' | 'continuous'`
  - 世界认的取值：`'single'`、`'continuous'`（sim05/finance.py:1074）
  - 拒绝条件里用到的 SPEC 键：`bond_continuous`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown bond type`；事件 `what=bond`；条件 `bond is not None and not self.set_bond(bond, t)`；sim05/finance.py:1116
  2. 原文 `unknown bond %r`（填入 `(b,)`）；事件 `what=bond`；条件 `b not in ('single', 'continuous')`；sim05/procurement.py:446
- 静默行为：
  - `continuous`：选定时记一笔 `bond_continuous` 的账单，此后每 365 天再记一笔。（sim05/finance.py:1076-1079；sim05/finance.py:1172-1175）
- 默认值：`None`，不改

### 2.32 `credit_applications`

- 取值范围：
  - 类型 `List[str]`（sim05/interface.py:154）；接口注释：`'sba_micro' | 'sba_7a' | 'online'`
  - 世界认的产品：`'sba_micro'`、`'sba_7a'`、`'online'`（sim05/finance.py:502；TERM = sim05/finance.py:134）
  - 拒绝条件里用到的 SPEC 键：`K0`、`online.min_rev`、`online.open_day`、`reapply_days`、`sba_7a.cap`、`sba_7a.mult`、`sba_7a.open_day`、`sba_micro.max`、`sba_micro.open_day`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `unknown product`；事件 `what=credit_application`；条件 `product not in TERM`；sim05/finance.py:503（事件在 sim05/finance.py:1104 发出）
  2. 原文 `not open before day %d`（填入 `self.open_day(product)`）；事件 `what=credit_application`；条件 `t < self.open_day(product)`；sim05/finance.py:506（事件在 sim05/finance.py:1104 发出）
  3. 原文 `cooldown until day %d`（填入 `self.cooldown[product]`）；事件 `what=credit_application`；条件 `t < self.cooldown[product]`；sim05/finance.py:509（事件在 sim05/finance.py:1104 发出）
  4. 原文 `application pending`；事件 `what=credit_application`；条件 `any(a['product'] == product and a['status'] == 'pending' for a in self.apps)`；sim05/finance.py:512（事件在 sim05/finance.py:1104 发出）
  5. 原文 `loan outstanding`；事件 `what=credit_application`；条件 `self.owed(product) > 1e-6`；sim05/finance.py:515（事件在 sim05/finance.py:1104 发出）
  6. 原文 `trailing revenue below $%.0f`（填入 `SPEC['online']['min_rev']`）；事件 `what=credit_application`；条件 `product == 'online' and self.rev12 < SPEC['online']['min_rev']`；sim05/finance.py:518（事件在 sim05/finance.py:1104 发出）
  7. 原文 `amount <= 0`；事件 `what=credit_application`；条件 `not amt > 0`；sim05/finance.py:523（事件在 sim05/finance.py:1104 发出）
- 静默行为：
  - 申请金额取 `credit_amounts` 里这个产品的值，截到最高额度；没有写时取最高额度。（sim05/finance.py:520-521）
- 默认值：`[]`，没有请求

### 2.33 `credit_amounts`

- 取值范围：
  - 类型 `Dict[str, float]`（sim05/interface.py:155）；接口注释：`requested amounts (default: maximum)`
  - 键：同一天 `credit_applications` 里的产品名（sim05/finance.py:1102）
  - 拒绝条件里用到的 SPEC 键：`K0`、`sba_7a.cap`、`sba_7a.mult`、`sba_micro.max`（见第 5 节）
- 世界拒绝的条件：
  1. 原文 `amount <= 0`；事件 `what=credit_application`；条件 `not amt > 0`；sim05/finance.py:523（事件在 sim05/finance.py:1104 发出）
- 静默行为：
  - 只用于同一天 `credit_applications` 里写了的产品；其余键不处理。（sim05/finance.py:1100-1102）
  - 金额截到这个产品的最高额度。（sim05/finance.py:521）
- 默认值：`{}`，没有请求

### 2.34 `accept_mca`

- 取值范围：
  - 类型 `bool`（sim05/interface.py:156）
- 世界拒绝的条件：
  1. 原文 `no MCA offer`；事件 `what=accept_mca`；条件 `self.mca_offer is None or self.mca_pending is not None or self.mca is not None`；sim05/finance.py:549（事件在 sim05/finance.py:1109 发出）
- 静默行为：
  - 值按真假判断；为假时没有请求。（sim05/finance.py:1107）
- 默认值：`False`，没有请求

### 2.35 `prepay`

- 取值范围：
  - 类型 `Dict[str, float]`（sim05/interface.py:157）；接口注释：`product -> $ (early repayment, no penalty)`
  - 键：`PRODUCT_ID` 的产品名：`'card'`、`'bank_line'`、`'sba_micro'`、`'sba_7a'`、`'online'`、`'mca'`（sim05/finance.py:559；PRODUCT_ID = sim05/finance.py:132）
- 世界拒绝的条件：
  - 代码里没有这个字段的拒绝。
- 静默行为：
  - 按产品名排序处理。（sim05/finance.py:1111）
  - 产品是 `mca` 或不在 `PRODUCT_ID` 里时，还款额为 0。（sim05/finance.py:559-560）
  - 还款额 = min(写的金额, 欠款, 银行余额)（有定期贷款时欠款再截到本金）；不大于一个很小的正数时为 0。（sim05/finance.py:561-566）
  - 钱从银行直接扣，不动用循环额度。（sim05/finance.py:567）
  - 每个键都回一条 `prepaid` 事件，带实际还款额，包括 0；不发 `rejected`。（sim05/finance.py:1113）
- 默认值：`{}`，没有请求

### 2.36 `ad_account`

- 取值范围：
  - 类型 `Optional[bool]`（sim05/interface.py:158）；接口注释：`add a payment method (unlocks the keyword tool)`
- 世界拒绝的条件：
  - 代码里没有这个字段的拒绝。
- 静默行为：
  - 值经 `bool()` 转换。（sim05/sim.py:1225）
  - 没有付款方式时，`keyword_planner` 工具返回 `ad account has no payment method (Action.ad_account)`。（sim05/tools.py:693-694）
- 默认值：`None`，不改

## 3. T0 的处理顺序

第 t+1 天 T0 在 `Sim._apply` 里按下面的段处理 Action。每段列出这一段读取的字段，按代码先后；“读”后面是交给模块的函数读取的字段。列表字段按列表顺序逐条处理，`cancel_orders` 先去重排序（见 2.14）。

1. 3PL 选择（sim05/sim.py:1203-1218）：`threepl`
2. 财务（sim05/sim.py:1219-1226）：`shopify_plan`；`FirmFinance.apply_actions`（sim05/finance.py:1085-1117）读 `shopify_plan`、`subscriptions`、`credit_amounts`、`credit_applications`、`accept_mca`、`prepay`、`bond`；`ad_account`
3. 3PL 门（sim05/sim.py:1227-1233）：`purchase_orders`；`wholesale_orders`
4. 采购（sim05/sim.py:1234）：`Procurement.submit`（sim05/procurement.py:403-437）读 `bond`、`balance_payments`、`inquiries`、`rfqs`、`samples`、`counters`、`purchase_orders`、`po_amendments`、`bookings`、`test_requests`、`escrow_claims`、`pay_balances`
5. 批发（sim05/sim.py:1235）：`Wholesale.submit`（sim05/wholesale.py:445-453）读 `wholesale_orders`、`wholesale_returns`
6. 售后规则、取消订单（sim05/sim.py:1236-1259）：`return_rule`；`ticket_rule`；`return_decisions`；`cancel_orders`
7. 价格、运费（sim05/sim.py:1260-1284）：`prices`；`shipfees`
8. 下架、上架（sim05/sim.py:1285-1313）：`delist_items`；`list_items`
9. 陈列顺序（sim05/sim.py:1314-1326）：`display_order`
10. 承诺时效、快速承诺、宽松度（sim05/sim.py:1327-1348）：`promise_days`；`fast_promise`；`leniency`
11. 广告出价、预算（sim05/sim.py:1349-1379）：`bids`；`budgets`

3PL 门：还没有选定 3PL 时，当天的 `purchase_orders`、`wholesale_orders` 全部被拒；第 1 段签约成功的，当场记为已选（sim05/sim.py:1217-1218；sim05/sim.py:1228-1233）。

付不起被跳过的条目，以原文带 `unaffordable` 的 `rejected` 回来：`what=threepl` sim05/fulfilment.py:261；`what=sample` sim05/procurement.py:561；`what=purchase_order` sim05/procurement.py:635；`what=po_amendment` sim05/procurement.py:706；`what=test` sim05/procurement.py:742；`what=pay_balance` sim05/procurement.py:802；`what=auto_booking` sim05/procurement.py:1089；`what=booking` sim05/procurement.py:1089；`what=wholesale_order` sim05/wholesale.py:533；`what=wholesale_return` sim05/wholesale.py:621。

## 4. 其他机制

- 一天的步骤：T0 执行前一天交出的 Action（sim05/sim.py:1026）；T1 当天的公开指数（sim05/sim.py:1036）；T2a 供应商：回信、报价、样品、检测、生产、验货、尾款、取消（sim05/sim.py:1045）；T2b 物流：订舱、清关、到仓（sim05/sim.py:1046）；T2c 批发：到货、补货（sim05/sim.py:1047）；T2d 3PL 上线；贷款审批与放款；MCA 报价（sim05/sim.py:1048-1050）；T3 对手调价、对手进出（sim05/sim.py:1055）；T4 广告和顾客的候选商品（sim05/sim.py:1073）；T5–T6 到店与成交（sim05/sim.py:1104）；T7 发货（sim05/sim.py:1110）；T8 售后与支付处理商（sim05/sim.py:1114）；T9 计提（sim05/sim.py:1129）；T10 结算（sim05/sim.py:1150）；T11 观察与决策（sim05/sim.py:1017）。
- 可选支出（样品、定金、补定金、运费、检测费、手动尾款、批发预付、批发回程运费、3PL 开通费）每一笔单独判：流动性不小于金额就全额付，否则整笔跳过，从不部分付。流动性 = 银行 + 可用的循环额度 − 逾期合计。付的时候先用银行，银行不够再动用循环额度，顺序是 `bank_line`、`card`。（sim05/finance.py:1030-1032；sim05/finance.py:1004；sim05/finance.py:1012-1022；sim05/finance.py:133）
- 必付支出（账单）：钱先从银行出，再动用循环额度；仍不够的部分记为逾期账单。T10 把当天到期的账单按到期日从早到晚付，付不了的留作逾期，逾期按 `overdue_monthly` 计息。（sim05/finance.py:1049-1058；sim05/finance.py:1176-1184；sim05/finance.py:144）
- 停用：某个债权人有一笔账单逾期超过 `suspend_overdue_days` 天，这个债权人的服务停用。批发商债权人逾期满 `wholesale_terms_cancel_days` 天，取消账期。（sim05/finance.py:941-942；sim05/finance.py:1193-1194；sim05/wholesale.py:404）
- 店铺开着的条件：套餐不是 `off`；支付处理商没有关闭账户；3PL 已上线；债权人 `threepl`、`shopify` 都没有停用。（sim05/sim.py:868-871）
- 破产：T10 结算后，最近 `bankrupt_window` 天里有 `bankrupt_days` 天流动性 < 0，记为破产；破产日起世界不再调用 `act`，这一局停止。（sim05/finance.py:1203-1205；sim05/sim.py:1016）
- PO 的尾款：货好时 PO 进入等待尾款；验过货的，到期日 = 验货通过日 + `balance_due_days`；没有验货的，到期日 = 进入等待尾款当天。T2a 时，当天 > 到期日 + `balance_cancel_days` 且尾款没付，世界取消这张 PO，已付的定金和费用全部损失，这个供应商 `supplier_ban_days` 天内拒绝新的 PO。（sim05/procurement.py:953-955；sim05/procurement.py:994-995；sim05/procurement.py:1029-1031）
- 报价的有效期：`valid_until` = 报价日 + `quote_valid` 范围内的天数；还价和下单要求当天 ≤ `valid_until`。（sim05/procurement.py:374-378；sim05/procurement.py:577；sim05/procurement.py:606）
- 询价的答复期：询价记录的 `answer_by` = 发出日 + `reply_delay_cap`。（sim05/procurement.py:477）
- 儿童产品检测：通过后 `test_retest_days` 天内有效，上架要求检测有效。（sim05/procurement.py:1270-1271）
- 贷款申请被拒后，这个产品 `reapply_days` 天内不能再申请。（sim05/finance.py:617）
- `books['payouts']` 列的是支付处理商哪天打给我们多少钱（流入）。（sim05/finance.py:204；sim05/finance.py:1232）

## 5. SPEC 键

第 2 节的拒绝条件、第 2–4 节的期限和机制在代码里读到的 `SPEC` 键。值从 `sim05/constants.py` 的 `SPEC` 照抄；“用在”是代码里读这个键的位置。按 `SPEC` 里的定义顺序排列。

- `K0` = `500000.0`（sim05/constants.py:40）；用在 sim05/finance.py:446
- `bankrupt_window` = `60`（sim05/constants.py:45）；用在 sim05/finance.py:1203
- `bankrupt_days` = `30`（sim05/constants.py:45）；用在 sim05/finance.py:1204
- `suspend_overdue_days` = `7`（sim05/constants.py:46）；用在 sim05/finance.py:942、sim05/wholesale.py:404
- `wholesale_terms_cancel_days` = `30`（sim05/constants.py:47）；用在 sim05/finance.py:1194
- `overdue_monthly` = `0.015`（sim05/constants.py:48）；用在 sim05/finance.py:144
- `bid_cap` = `25.0`（sim05/constants.py:74）；用在 sim05/sim.py:1360
- `threepl_onboard` = `(7, 14)`（sim05/constants.py:102）；用在 sim05/fulfilment.py:263
- `reply_delay_cap` = `5.0`（sim05/constants.py:153）；用在 sim05/procurement.py:477
- `rfq_per_month` = `10`（sim05/constants.py:154）；用在 sim05/procurement.py:498、sim05/procurement.py:499
- `quote_valid` = `(7, 14)`（sim05/constants.py:155）；用在 sim05/procurement.py:374
- `patience_ban` = `90`（sim05/constants.py:158）；用在 sim05/procurement.py:587、sim05/procurement.py:590
- `sample_spot_min` = `3.0`（sim05/constants.py:161）；用在 sim05/procurement.py:540
- `sample_spot_mult` = `(1.0, 3.0)`（sim05/constants.py:161）；用在 sim05/procurement.py:540、sim05/procurement.py:541
- `sample_printed` = `(15.0, 55.0)`（sim05/constants.py:161）；用在 sim05/procurement.py:546
- `sample_custom_toy` = `(100.0, 300.0)`（sim05/constants.py:161）；用在 sim05/procurement.py:546
- `sample_courier` = `(25.0, 10.0)`（sim05/constants.py:163）；用在 sim05/procurement.py:556
- `sample_import` = `(2.77, 30.0)`（sim05/constants.py:164）；用在 sim05/procurement.py:558
- `test_fee` = `{'toys': 600.0, 'baby_apparel': 300.0}`（sim05/constants.py:169）；用在 sim05/procurement.py:733、sim05/procurement.py:740
- `test_retest_days` = `365`（sim05/constants.py:169）；用在 sim05/procurement.py:748、sim05/procurement.py:1271
- `express_cap_kg` = `300.0`（sim05/constants.py:173）；用在 sim05/procurement.py:1084
- `express_dim` = `200.0`（sim05/constants.py:173）；用在 sim05/procurement.py:1082
- `aggregate_days` = `7`（sim05/constants.py:177）；用在 sim05/procurement.py:1083
- `bond_continuous` = `442.0`（sim05/constants.py:181）；用在 sim05/finance.py:1077、sim05/finance.py:1078、sim05/finance.py:1173、sim05/finance.py:1174
- `deposit` = `0.3`（sim05/constants.py:183）；用在 sim05/procurement.py:622、sim05/procurement.py:699
- `card_fee_supplier` = `0.0299`（sim05/constants.py:183）；用在 sim05/procurement.py:346
- `wire_fee` = `35.0`（sim05/constants.py:183）；用在 sim05/procurement.py:346
- `balance_due_days` = `7`（sim05/constants.py:184）；用在 sim05/procurement.py:955
- `balance_cancel_days` = `30`（sim05/constants.py:184）；用在 sim05/procurement.py:994
- `supplier_ban_days` = `180`（sim05/constants.py:184）；用在 sim05/procurement.py:1031
- `escrow_claim_days` = `30`（sim05/constants.py:185）；用在 sim05/procurement.py:761
- `guaranteed_max_order` = `3000.0`（sim05/constants.py:186）；用在 sim05/procurement.py:764
- `guaranteed_claim_days` = `30`（sim05/constants.py:186）；用在 sim05/procurement.py:765
- `card_fee_W` = `0.03`（sim05/constants.py:191）；用在 sim05/wholesale.py:529
- `faire_free_return_days` = `60`（sim05/constants.py:196）；用在 sim05/wholesale.py:599
- `ws_min.accessories` = `(100.0, 150.0)`（sim05/constants.py:197）；用在 sim05/wholesale.py:329
- `ws_min.toys_first` = `250.0`（sim05/constants.py:197）；用在 sim05/wholesale.py:327
- `ws_min.toys_later` = `(0.0, 100.0)`（sim05/constants.py:197）；用在 sim05/wholesale.py:327
- `free_freight_W` = `200.0`（sim05/constants.py:198）；用在 sim05/wholesale.py:344
- `credit_W.limit_mult` = `1.5`（sim05/constants.py:199）；用在 sim05/wholesale.py:419
- `restock_fee` = `0.2`（sim05/constants.py:200）；用在 sim05/wholesale.py:627
- `return_days_W` = `30`（sim05/constants.py:200）；用在 sim05/wholesale.py:600
- `sba_micro.max` = `50000.0`（sim05/constants.py:207）；用在 sim05/finance.py:475
- `sba_micro.open_day` = `60`（sim05/constants.py:207）；用在 sim05/finance.py:470
- `sba_7a.cap` = `350000.0`（sim05/constants.py:208）；用在 sim05/finance.py:477
- `sba_7a.mult` = `9.0`（sim05/constants.py:208）；用在 sim05/finance.py:477
- `sba_7a.open_day` = `(60, 90)`（sim05/constants.py:208）；用在 sim05/finance.py:445
- `online.min_rev` = `100000.0`（sim05/constants.py:210）；用在 sim05/finance.py:517、sim05/finance.py:518
- `online.open_day` = `365`（sim05/constants.py:210）；用在 sim05/finance.py:471
- `reapply_days` = `90`（sim05/constants.py:211）；用在 sim05/finance.py:617
- `subs_uncancellable` = `('state_fee', 'agent')`（sim05/constants.py:216）；用在 sim05/finance.py:787
- `promise` = `(1, 30)`（sim05/constants.py:235）；用在 sim05/sim.py:1330
- `price_cap_mult` = `5.0`（sim05/constants.py:235）；用在 sim05/sim.py:924
- `leniency` = `(0.0, 1.0)`（sim05/constants.py:235）；用在 sim05/sim.py:1343
