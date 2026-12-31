"""Generate agent05solo/prompts/world_rules.md from the sim05 source code.

    python3 -B -m agent05solo.gen_world_rules [--out PATH] [--check]

Read-only.  Imports sim05.interface (Action, request dataclasses, PUBLIC, LATENT_NAMES) and sim05.constants (SPEC);
every other sim05 file (and sim_v04.py, for SUBCATS) is read as text and parsed with ast.  No model calls.  Same input -> byte-identical output.

Mechanical parts: field types and defaults (interface), every rejection site (text, event name, guard, file:line),
the field order of each T0 segment, enumerations, and the SPEC keys used by rejection guards and by the anchored
deadline / mechanism lines.  Curated parts (silent behaviours, mechanisms, step labels) are short neutral texts
whose code lines are found by regex anchors at generation time; a missing anchor is an error.
"""
import argparse
import ast
import dataclasses
import difflib
import io
import os
import re
import sys
import tokenize
import typing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim05 import interface as _I            # noqa: E402  (Action, request dataclasses, PUBLIC, LATENT_NAMES)
from sim05.constants import SPEC              # noqa: E402

SIM_DIR = os.path.join(ROOT, 'sim05')
DEFAULT_OUT = os.path.join(ROOT, 'agent05solo', 'prompts', 'world_rules.md')
FIELDS = tuple(f.name for f in dataclasses.fields(_I.Action))

# slot (the `field` / `what` value of a rejected event) -> Action fields
SLOT_FIELDS = {
    'threepl': ('threepl',), 'shopify_plan': ('shopify_plan',), 'subscription': ('subscriptions',),
    'credit_application': ('credit_applications',), 'accept_mca': ('accept_mca',), 'bond': ('bond',),
    'purchase_orders': ('purchase_orders',), 'purchase_order': ('purchase_orders',),
    'auto_booking': ('purchase_orders',), 'booking': ('bookings',),
    'wholesale_orders': ('wholesale_orders',), 'wholesale_order': ('wholesale_orders',),
    'balance_payments': ('balance_payments',), 'inquiry': ('inquiries',), 'rfq': ('rfqs',), 'sample': ('samples',),
    'counter': ('counters',), 'po_amendment': ('po_amendments',), 'test': ('test_requests',),
    'escrow_claim': ('escrow_claims',), 'pay_balance': ('pay_balances',), 'wholesale_return': ('wholesale_returns',),
    'return_rule': ('return_rule',), 'ticket_rule': ('ticket_rule',), 'cancel_orders': ('cancel_orders',),
    'prices': ('prices', 'shipfees'), 'shipfees': ('shipfees',), 'delist_items': ('delist_items',),
    'list_items': ('list_items',), 'display_order': ('display_order',), 'promise_days': ('promise_days',),
    'leniency': ('leniency',), 'bids': ('bids',), 'budgets': ('budgets',),
}
# (file, reason text) -> further fields the rejection belongs to
EXTRA_FIELDS = {('finance.py', 'amount <= 0'): ('credit_amounts',)}

BANNED = ('建议', '注意', '应该', '考虑', '最好', '务必', '最省', '便宜得多', '必看', '异常', '禁忌')


# ===================================================================================================== source index
class Src:
    """one sim05 file: text, lines, ast with parent links, comments by line."""

    def __init__(self, rel):
        self.rel = rel
        with open(os.path.join(SIM_DIR, rel), encoding='utf-8') as fh:
            self.text = fh.read()
        self.lines = self.text.splitlines()
        self.tree = ast.parse(self.text)
        self.parent = {}
        for node in ast.walk(self.tree):
            for ch in ast.iter_child_nodes(node):
                self.parent[ch] = node
        self.funcs = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.FunctionDef):
                self.funcs.setdefault(self.qualname(node), []).append(node)

    def seg(self, node):
        return ' '.join(ast.get_source_segment(self.text, node).replace('\\\n', ' ').split())

    def enclosing(self, node, kinds):
        p = self.parent.get(node)
        while p is not None and not isinstance(p, kinds):
            p = self.parent.get(p)
        return p

    def func_of(self, node):
        return self.enclosing(node, (ast.FunctionDef, ast.AsyncFunctionDef))

    def class_of(self, node):
        return self.enclosing(node, ast.ClassDef)

    def qualname(self, func):
        cls = self.class_of(func)
        return ('%s.%s' % (cls.name, func.name)) if cls is not None else func.name

    def func(self, qualname):
        """FunctionDef by 'Class.method' or 'function'."""
        hits = self.funcs.get(qualname, [])
        if len(hits) != 1:
            raise LookupError('%s: %d functions named %s' % (self.rel, len(hits), qualname))
        return hits[0]

    def methods(self, cls, name):
        return [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name]

    def module_assign(self, name):
        for n in self.tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                return n
        raise LookupError('%s: no module-level %s' % (self.rel, name))

    def comments(self):
        out = {}
        for tok in tokenize.generate_tokens(io.StringIO(self.text).readline):
            if tok.type == tokenize.COMMENT:
                out[tok.start[0]] = tok.string.lstrip('#').strip()
        return out


_SRC = {}


def src(rel):
    if rel not in _SRC:
        _SRC[rel] = Src(rel)
    return _SRC[rel]


def sim_files():
    return sorted(f for f in os.listdir(SIM_DIR) if f.endswith('.py'))


# ===================================================================================================== anchors
class Anchor:
    """a code line (or line range) found by regex inside one function (or the whole file when func is None)."""

    def __init__(self, rel, func, rx, rx_end=None):
        self.rel, self.funcname, self.rx, self.rx_end = rel, func, rx, rx_end

    def resolve(self):
        s = src(self.rel)
        if self.funcname is None:
            lo, hi = 1, len(s.lines)
        else:
            f = s.func(self.funcname)
            lo, hi = f.lineno, f.end_lineno
        hits = [i for i in range(lo, hi + 1) if re.search(self.rx, s.lines[i - 1])]
        if not hits or (self.funcname is None and len(hits) != 1):
            raise LookupError('anchor %s %s %r: %d hits' % (self.rel, self.funcname, self.rx, len(hits)))
        a = hits[0]
        b = a
        if self.rx_end is not None:
            ends = [i for i in range(a, hi + 1) if re.search(self.rx_end, s.lines[i - 1])]
            if not ends:
                raise LookupError('anchor end %s %s %r' % (self.rel, self.funcname, self.rx_end))
            b = ends[0]
        return a, b

    def ref(self):
        a, b = self.resolve()
        return loc(self.rel, a, b)


def A(rel, func, rx, rx_end=None):
    return Anchor(rel, func, rx, rx_end)


def loc(rel, a, b=None):
    return 'sim05/%s:%d' % (rel, a) if b is None or b == a else 'sim05/%s:%d-%d' % (rel, a, b)


def refs(anchors):
    return '；'.join(x.ref() for x in anchors)


# ===================================================================================================== SPEC refs
def spec_path(s, node):
    """key path of an outermost SPEC[...] subscript, else None."""
    if not isinstance(node, ast.Subscript):
        return None
    p = s.parent.get(node)
    if isinstance(p, ast.Subscript) and p.value is node:
        return None
    chain, n = [], node
    while isinstance(n, ast.Subscript):
        chain.append(n.slice)
        n = n.value
    if not (isinstance(n, ast.Name) and n.id == 'SPEC'):
        return None
    keys = []
    for k in reversed(chain):
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            keys.append(k.value)
        else:
            break
    return tuple(keys) if keys else None


def _is_self_attr(n):
    return isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'self'


def _target_names(t):
    """names bound by an assignment target (plain names and tuple / list unpacking only)."""
    if isinstance(t, ast.Name):
        return {t.id}
    if isinstance(t, ast.Starred):
        return _target_names(t.value)
    if isinstance(t, (ast.Tuple, ast.List)):
        out = set()
        for e in t.elts:
            out |= _target_names(e)
        return out
    return set()


_ASSIGN_CACHE = {}


def _func_assigns(func):
    """{name: [assignments]} of plain-name targets inside func (cached by node id)."""
    key = ('f', id(func))
    if key not in _ASSIGN_CACHE:
        d = {}
        for n in ast.walk(func):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and n.value is not None:
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                for nm in sorted(set().union(*(_target_names(t) for t in tg))):
                    d.setdefault(nm, []).append(n)
        _ASSIGN_CACHE[key] = (func, d)
    return _ASSIGN_CACHE[key][1]


def _assigns_to_name(func, name):
    return _func_assigns(func).get(name, [])


def _none_test(s, n):
    """True when n is only compared with `is` / `is not` (its value does not matter)."""
    p = s.parent.get(n)
    return isinstance(p, ast.Compare) and all(isinstance(o, (ast.Is, ast.IsNot)) for o in p.ops)


def _assigns_to_attr(cls, attr):
    key = ('c', id(cls))
    if key not in _ASSIGN_CACHE:
        d = {}
        for n in ast.walk(cls):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and n.value is not None:
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                names = []
                for t in tg:
                    base = t.value if isinstance(t, ast.Subscript) else t
                    if _is_self_attr(base) and base.attr not in names:
                        names.append(base.attr)
                for nm in names:
                    d.setdefault(nm, []).append(n)
        _ASSIGN_CACHE[key] = (cls, d)
    return _ASSIGN_CACHE[key][1].get(attr, [])


def collect_spec(s, nodes, func, depth, seen=None):
    """{(key path, rel, line)} of SPEC subscripts in nodes, following local names, self methods (up to `depth` steps)
    and self attributes of the same class (only SPEC written straight into the attribute)."""
    seen = {} if seen is None else seen          # node id -> deepest depth already followed

    def follow(key, d):
        if seen.get(key, -1) >= d:
            return False
        seen[key] = d
        return True

    out = set()
    cls = s.class_of(func) if func is not None else None
    for root in nodes:
        for n in ast.walk(root):
            p = spec_path(s, n)
            if p is not None:
                out.add((p, s.rel, n.lineno))
            if depth <= 0 or _none_test(s, n):
                continue
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and func is not None:
                for asg in _assigns_to_name(func, n.id):
                    if follow(id(asg), depth - 1):
                        out |= collect_spec(s, [asg.value], func, depth - 1, seen)
            elif _is_self_attr(n) and isinstance(n.ctx, ast.Load) and cls is not None:
                call = s.parent.get(n)
                meths = s.methods(cls, n.attr)
                if meths and isinstance(call, ast.Call) and call.func is n:
                    for m in meths:
                        if follow(id(m), depth - 1):
                            out |= collect_spec(s, m.body, m, depth - 1, seen)
                elif not meths:                          # state attribute: only SPEC written straight into it
                    for asg in _assigns_to_attr(cls, n.attr):
                        if follow(id(asg), 0):
                            out |= collect_spec(s, [asg.value], s.func_of(asg), 0, seen)
    return out


def spec_value(path):
    v = SPEC
    for k in path:
        v = v[k]
    return v


_SPEC_LINES = None


def spec_def_line(key):
    global _SPEC_LINES
    if _SPEC_LINES is None:
        cs = src('constants.py')
        node = cs.module_assign('SPEC').value
        _SPEC_LINES = {kw.arg: kw.lineno for kw in node.keywords}
    return _SPEC_LINES[key]


def latent_path(path):
    return any(k in _I.LATENT_NAMES for k in path)


# ===================================================================================================== rejection sites
@dataclasses.dataclass
class Site:
    slot: str
    key: str                   # 'field' or 'what'
    text: str                  # reason template, verbatim
    args: typing.Optional[str]  # format arguments (source)
    rel: str
    line: int                  # line of the text
    emit: int                  # line where the rejected event is made
    cond: list
    func: str
    spec: set

    @property
    def fields(self):
        if self.slot not in SLOT_FIELDS:
            raise KeyError('rejection slot %r (%s:%d) has no Action field' % (self.slot, self.rel, self.emit))
        return SLOT_FIELDS[self.slot] + EXTRA_FIELDS.get((self.rel, self.text), ())


def _const(n):
    return n.value if isinstance(n, ast.Constant) else None


def _reads_field(s, node):
    return any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'a'
               and n.attr in FIELDS for n in ast.walk(node))


def _guards(s, node, stop):
    """enclosing if-tests, loops and except handlers of node inside function stop, outermost first ('not (...)' for
    else branches; loops over an Action field are left out)."""
    out, child, p = [], node, s.parent.get(node)
    while p is not None and p is not stop:
        if isinstance(p, ast.If):
            if any(x is child for x in p.body):
                out.append(s.seg(p.test))
            elif any(x is child for x in p.orelse):
                out.append('not (%s)' % s.seg(p.test))
        elif isinstance(p, ast.For) and any(x is child for x in p.body) and not _reads_field(s, p.iter):
            out.append('for %s in %s' % (s.seg(p.target), s.seg(p.iter)))
        elif isinstance(p, ast.ExceptHandler):
            tr = s.parent.get(p)
            body = '; '.join(s.seg(x) for x in tr.body)
            out.append('try: %s except %s' % (body, s.seg(p.type) if p.type is not None else ''))
        child, p = p, s.parent.get(p)
    return out[::-1]


def _event_key(s):
    """'field' or 'what': the keyword the module's _reject puts the slot under."""
    for f in ast.walk(s.tree):
        if isinstance(f, ast.FunctionDef) and f.name == '_reject':
            for n in ast.walk(f):
                if isinstance(n, ast.Call):
                    kws = {k.arg for k in n.keywords}
                    if 'field' in kws:
                        return 'field'
                    if 'what' in kws:
                        return 'what'
    return 'what'


def _reject_parts(call):
    """(slot node, reason node, key) of a call that makes a rejected event, else None."""
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
    kw = {k.arg: k.value for k in call.keywords}
    if name == '_reject' and len(call.args) >= 3:
        return call.args[1], call.args[2], None
    if name == '_ev' and len(call.args) >= 2 and _const(call.args[1]) == 'rejected':
        return kw.get('what'), kw.get('reason'), 'what'
    if name == 'dict' and _const(kw.get('kind')) == 'rejected':
        if 'what' in kw:
            return kw['what'], kw.get('reason'), 'what'
        return kw.get('field'), kw.get('reason'), 'field'
    return None


def _template(s, node):
    """(text, args) of a reason expression: 'literal' or 'literal' % (...)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, None, node
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) \
            and isinstance(node.left.value, str):
        return node.left.value, s.seg(node.right), node.left
    return None


def _slots(s, func, node):
    """[(slot, extra guard or None)] of the slot expression."""
    if isinstance(node, ast.Constant):
        return [(node.value, None)]
    if isinstance(node, ast.Name):
        for asg in _assigns_to_name(func, node.id):
            v = asg.value
            if isinstance(v, ast.IfExp) and isinstance(v.body, ast.Constant) and isinstance(v.orelse, ast.Constant):
                t = s.seg(v.test)
                return [(v.body.value, t), (v.orelse.value, 'not (%s)' % t)]
            if isinstance(v, ast.Constant):
                return [(v.value, None)]
    raise ValueError('%s:%d: cannot resolve slot %s' % (s.rel, node.lineno, s.seg(node)))


def _false_params(func):
    a = func.args
    names = [x.arg for x in a.args]
    defs = a.defaults
    return {n for n, d in zip(names[len(names) - len(defs):], defs) if isinstance(d, ast.Constant) and d.value is False}


def _call_passes(call, func, name):
    for k in call.keywords:
        if k.arg == name:
            return not (isinstance(k.value, ast.Constant) and not k.value.value)
    names = [x.arg for x in func.args.args][1:]          # drop self
    if name in names and names.index(name) < len(call.args):
        return True
    return False


def _reasons(s, func, call, reason):
    """[(text, args, text node, guard list, func qualname, extra SPEC nodes, owner func)] of a reason expression."""
    t = _template(s, reason)
    if t is not None:
        return [(t[0], t[1], t[2], None, None, [reason], func)]
    cls = s.class_of(func)
    if isinstance(reason, ast.Name):                    # why = self._helper(...); returns the strings
        for asg in _assigns_to_name(func, reason.id):
            v = asg.value
            if isinstance(v, ast.Call) and _is_self_attr(v.func) and cls is not None:
                (helper,) = s.methods(cls, v.func.attr)
                off = _false_params(helper)
                out = []
                for r in ast.walk(helper):
                    if isinstance(r, ast.Return) and r.value is not None:
                        tt = _template(s, r.value)
                        if tt is None:
                            continue
                        g = _guards(s, r, helper)
                        used = {n.id for x in g for n in ast.walk(ast.parse(x, mode='eval'))
                                if isinstance(n, ast.Name)}
                        if any(p in used and not _call_passes(v, helper, p) for p in off):
                            continue
                        out.append((tt[0], tt[1], tt[2], g, s.qualname(helper), [r], helper))
                return out
    if isinstance(reason, ast.Attribute) and reason.attr == 'last_reject' and _is_self_attr(reason.value):
        obj = reason.value.attr                          # self.<obj>.last_reject: the last self.<obj>.<meth>() call
        calls = [n for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and _is_self_attr(n.func.value) and n.func.value.attr == obj and n.lineno <= call.lineno]
        meth = max(calls, key=lambda n: (n.lineno, n.col_offset)).func.attr
        owners = []
        for c in ast.walk(s.tree):
            if isinstance(c, ast.ClassDef) and s.methods(c, meth) and _assigns_to_attr(c, 'last_reject'):
                owners.extend(s.methods(c, meth))
        if len(owners) != 1:
            raise ValueError('%s:%d: %d owners of %s' % (s.rel, call.lineno, len(owners), meth))
        m = owners[0]
        out = []
        for asg in _assigns_to_attr(s.class_of(m), 'last_reject'):
            if s.func_of(asg) is not m:
                continue
            tt = _template(s, asg.value)
            if tt is None or tt[0] == '':
                continue
            out.append((tt[0], tt[1], tt[2], _guards(s, asg, m), s.qualname(m), [asg.value], m))
        return out
    raise ValueError('%s:%d: cannot resolve reason %s' % (s.rel, reason.lineno, s.seg(reason)))


def rejection_sites():
    """every rejected event the world can make, one Site per (slot, reason text)."""
    sites = []
    for rel in sim_files():
        s = src(rel)
        key0 = _event_key(s)
        for call in ast.walk(s.tree):
            if not isinstance(call, ast.Call):
                continue
            parts = _reject_parts(call)
            if parts is None:
                continue
            func = s.func_of(call)
            if func is None or func.name == '_reject':
                continue
            slot_node, reason, key = parts
            key = key or key0
            guards = _guards(s, call, func)
            for slot, sg in _slots(s, func, slot_node):
                for text, args, tnode, g, fq, nodes, owner in _reasons(s, func, call, reason):
                    cond = list(g) if g is not None else list(guards)
                    if sg is not None:
                        cond = [sg] + cond
                    spec_nodes = list(nodes)
                    own = owner
                    if g is None:
                        spec_nodes += [_test_nodes(s, call, func)]
                    else:
                        spec_nodes += [_test_nodes(s, nodes[0], owner)]
                    spec = set()
                    for n in spec_nodes:
                        if n is not None:
                            spec |= collect_spec(s, n if isinstance(n, list) else [n], own, 4)
                    sites.append(Site(slot=slot, key=key, text=text, args=args, rel=rel, line=tnode.lineno,
                                      emit=call.lineno, cond=cond, func=fq or s.qualname(func),
                                      spec={(p, r, ln) for p, r, ln in spec}))
    return sites


def _test_nodes(s, node, stop):
    out, child, p = [], node, s.parent.get(node)
    while p is not None and p is not stop:
        if isinstance(p, ast.If):
            out.append(p.test)
        child, p = p, s.parent.get(p)
    return out


def _file_rank(rel):
    return (0, rel) if rel == 'sim.py' else (1, rel)


def sites_by_field(sites):
    out = {f: [] for f in FIELDS}
    for x in sites:
        for f in x.fields:
            out[f].append(x)
    for f in out:
        out[f].sort(key=lambda x: (_file_rank(x.rel), x.emit, x.line, x.slot))
    return out


# ===================================================================================================== field facts
def action_ast():
    s = src('interface.py')
    (cls,) = [n for n in s.tree.body if isinstance(n, ast.ClassDef) and n.name == 'Action']
    return s, cls


def field_facts():
    """{field: dict(ann, default, comment, line)} from interface.py."""
    s, cls = action_ast()
    com = s.comments()
    out = {}
    defaults = {f.name: f for f in dataclasses.fields(_I.Action)}
    for n in cls.body:
        if isinstance(n, ast.AnnAssign):
            name = n.target.id
            f = defaults[name]
            d = f.default if f.default is not dataclasses.MISSING else f.default_factory()
            out[name] = dict(ann=s.seg(n.annotation), default=repr(d), comment=com.get(n.lineno), line=n.lineno,
                             dval=d)
    return out


def element_class(name):
    tp = {f.name: f.type for f in dataclasses.fields(_I.Action)}[name]
    if isinstance(tp, str):
        tp = typing.get_type_hints(_I.Action)[name]
    for a in typing.get_args(tp):
        if dataclasses.is_dataclass(a):
            return a
    return None


def element_facts(cls):
    s = src('interface.py')
    (node,) = [n for n in s.tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__]
    com = s.comments()
    out = []
    for n in node.body:
        if isinstance(n, ast.AnnAssign):
            d = (' = %s' % s.seg(n.value)) if n.value is not None else ''
            c = com.get(n.lineno)
            out.append(('`%s: %s%s`' % (n.target.id, s.seg(n.annotation), d)) + ('（接口注释：`%s`）' % c if c else ''))
    return node.lineno, out


def _tuple_in(rel, func, rx):
    """values of the first tuple / name compared with in / not in on the anchored line."""
    s = src(rel)
    a, _ = A(rel, func, rx).resolve()
    for n in ast.walk(s.tree):
        if isinstance(n, ast.Compare) and n.lineno == a and any(isinstance(o, (ast.In, ast.NotIn)) for o in n.ops):
            for c in n.comparators:
                if isinstance(c, ast.Tuple):
                    return [x.value for x in c.elts], loc(rel, a)
                if isinstance(c, ast.Name):
                    m = s.module_assign(c.id)
                    v = m.value
                    if isinstance(v, ast.Tuple):
                        return [x.value for x in v.elts], '%s；%s = %s' % (loc(rel, a), c.id, loc(rel, m.lineno))
                    if isinstance(v, ast.Call):            # dict(k=...)
                        return [k.arg for k in v.keywords], '%s；%s = %s' % (loc(rel, a), c.id, loc(rel, m.lineno))
    raise LookupError('no in / not in on %s:%d' % (rel, a))


def _dict_keys_assign(rel, func, rx):
    s = src(rel)
    a, _ = A(rel, func, rx).resolve()
    for n in ast.walk(s.tree):
        if isinstance(n, ast.Assign) and n.lineno == a and isinstance(n.value, ast.Call):
            return [k.arg for k in n.value.keywords], loc(rel, a)
    raise LookupError('no dict(...) assignment on %s:%d' % (rel, a))


def sub_codes():
    """{category: [codes]} from sim_v04.SUBCATS (the source of sim05.common.SUBS_OF / SUB_INDEX)."""
    path = os.path.join(ROOT, 'sim_v04.py')
    with open(path, encoding='utf-8') as fh:
        tree = ast.parse(fh.read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SUBCATS' for t in n.targets):
            out = {}
            for k, v in zip(n.value.keys, n.value.values):
                cat = [kw.value.value for kw in v.keywords if kw.arg == 'cat'][0]
                out.setdefault(cat, []).append(k.value)
            return out, n.lineno
    raise LookupError('sim_v04.SUBCATS')


def _fmt_vals(vals):
    return '、'.join('`%r`' % (v,) for v in vals)


def enum_lines():
    """{field: [line]}: the values the world accepts, each with its code line."""
    E = {}

    def add(field, label, vals_src):
        vals, where = vals_src
        E.setdefault(field, []).append('%s：%s（%s）' % (label, _fmt_vals(vals), where))

    add('shopify_plan', '世界认的取值', _tuple_in('sim.py', 'Sim._apply', r'a\.shopify_plan not in \('))
    add('return_rule', '世界认的取值', _tuple_in('sim.py', 'Sim._apply', r'a\.return_rule not in \('))
    add('ticket_rule', '世界认的取值', _tuple_in('sim.py', 'Sim._apply', r'a\.ticket_rule not in \('))
    add('balance_payments', '世界认的取值', _tuple_in('procurement.py', 'Procurement.submit',
                                                  r"g\('balance_payments'\) in \("))
    add('bond', '世界认的取值', _tuple_in('finance.py', 'FirmFinance.set_bond', r'kind not in \('))
    add('credit_applications', '世界认的产品', _tuple_in('finance.py', 'Credit.apply', r'product not in TERM'))
    add('prepay', '键：`PRODUCT_ID` 的产品名', _tuple_in('finance.py', 'Credit.prepay', r'product not in PRODUCT_ID'))
    add('subscriptions', '键：`Subscriptions.on` 的键',
        _dict_keys_assign('finance.py', 'Subscriptions.__init__', r'self\.on = dict\('))
    add('purchase_orders', '元素的 `mode`：None 或', _tuple_in('procurement.py', 'Procurement._purchase',
                                                          r'mode not in MODES'))
    add('purchase_orders', '元素的 `pay_method`', _tuple_in('procurement.py', 'Procurement._purchase',
                                                       r"pay not in \("))
    add('bookings', '元素的 `mode`', _tuple_in('procurement.py', 'Procurement._booking', r'mode not in MODES'))
    for f, fn in (('inquiries', '_inquiry'), ('rfqs', '_rfq'), ('samples', '_sample')):
        add(f, '元素的 `kind`', _tuple_in('procurement.py', 'Procurement.%s' % fn, r'kind not in KINDS'))
    E.setdefault('credit_amounts', []).append('键：同一天 `credit_applications` 里的产品名（%s）'
                                               % A('finance.py', 'FirmFinance.apply_actions',
                                                   r'aid = self\.credit\.apply\(p, amounts\.get\(p\)').ref())
    E.setdefault('threepl', []).append('元素的 `provider`：`public[\'threepl_quotes\']` 的下标，整数（%s；%s）' % (
        A('sim.py', 'Sim._apply', r'not isinstance\(prov, \(int, np\.integer\)\)').ref(),
        A('sim.py', 'Sim._build_public', r'threepl_quotes=\[dict\(q\)').ref()))
    E.setdefault('wholesale_orders', []).append('元素的 `c`：`toys`、`apparel`、`accessories`；`source`：`\'cat\'` 或 '
                                                 '`\'brand:<k>\'`（%s）' % A('wholesale.py', 'Wholesale._place',
                                                                            r"if src == 'cat':",
                                                                            r"elif src\.startswith\('brand:'\):").ref())
    subs, sline = sub_codes()
    codes = '；'.join('%s %s' % (c, ' '.join(subs[c])) for c in sorted(subs))
    where = 'sim_v04.py:%d；%s' % (sline, A('common.py', None, r'^SUB_INDEX = ').ref())
    E.setdefault('display_order', []).append('键：小类码（%s；%s）' % (codes, where))
    terms = 'TermId（%s）：`(\'head\', 小类码)`，或 `(\'brand\', 店铺公开 id)`，店铺公开 id 含 `\'us\'`（%s；%s；%s）' % (
        loc('interface.py', A('interface.py', None, r'^TermId = ').resolve()[0]),
        A('sim.py', 'Sim._valid_term', r"if term\[0\] == 'head':", r"return term\[0\] == 'brand'").ref(),
        A('sim.py', 'Sim._init_state', r"self\.brand_cats\['us'\] = list\(CATS\)").ref(),
        A('sim.py', 'Sim._build_public', r'terms\[c\] = \[tuple\(x\)').ref())
    for f in ('bids', 'budgets'):
        E.setdefault(f, []).append('键：' + terms)
    return E


# ===================================================================================================== curated texts
def S(text, *anchors):
    return (text, list(anchors))


SIM_APPLY = ('sim.py', 'Sim._apply')


def _sa(rx, rx_end=None):
    return A('sim.py', 'Sim._apply', rx, rx_end)


SILENT = {
    'list_items': [
        S('商品已经在架时直接跳过，不发 `rejected`。', _sa(r'if self\.mk\[c\]\.items\.listed\[j\]:', r'^\s+continue$')),
        S('上架时，价格和运费取世界记下的这件商品的价格和运费（`prices`、`shipfees` 写入的值）。',
          A('sim.py', 'Sim._list', r'p, fee = self\.price_book\[\(c, j\)\]')),
    ],
    'delist_items': [],
    'prices': [
        S('`prices` 和 `shipfees` 的键合在一起，按 tid 排序后逐个处理。',
          _sa(r'for tid in sorted\(set\(a\.prices\) \| set\(a\.shipfees\)\)')),
        S('只写运费不写价格时，价格取世界记下的值。', _sa(r'p = a\.prices\.get\(tid')),
        S('价格和运费经 `float()` 转换后再检查。', _sa(r'p, fee = float\(p\), float\(fee\)')),
        S('商品不在架时，价格只记下，上架时生效；商品在架时当天生效。',
          _sa(r'self\.price_book\[cj\] = \(p, fee\)', r'self\._set_price\(c, j, p, fee\)')),
        S('总价（价格加运费）超过上限时不拒绝，商品在观察里标为 `hidden`。上限 = 这个小类在架对手商品总价的中位数 × '
          '`price_cap_mult`；小类里没有在架对手商品时没有上限。',
          A('sim.py', 'Sim._cap', r'if not sel\.any\(\):', r"return SPEC\['price_cap_mult'\]"),
          A('sim.py', None, r'hidden=bool\(p_ \+ f_ > caps')),
    ],
    'shipfees': [
        S('`prices` 和 `shipfees` 的键合在一起，按 tid 排序后逐个处理。',
          _sa(r'for tid in sorted\(set\(a\.prices\) \| set\(a\.shipfees\)\)')),
        S('只写价格不写运费时，运费取世界记下的值；没有记录时为 0.0。', _sa(r'fee = a\.shipfees\.get\(tid')),
        S('价格和运费经 `float()` 转换后再检查。', _sa(r'p, fee = float\(p\), float\(fee\)')),
        S('总价（价格加运费）超过上限时不拒绝，商品在观察里标为 `hidden`（上限见 `prices`）。',
          A('sim.py', None, r'hidden=bool\(p_ \+ f_ > caps')),
    ],
    'display_order': [
        S('按小类码排序后逐个处理。', _sa(r'for code in sorted\(a\.display_order\)')),
        S('空列表表示这个小类用世界的默认排序。', _sa(r'self\.mk\[c\]\.our_order\[k\] = tids if tids else None')),
    ],
    'promise_days': [],
    'fast_promise': [
        S('值经 `bool()` 转换。', _sa(r'self\.fast_promise = bool\(a\.fast_promise\)')),
    ],
    'leniency': [
        S('值经 `float()` 转换；转换失败按 NaN 处理，随后被拒。', _sa(r'lv = float\(a\.leniency\)', r"lv = float\('nan'\)")),
    ],
    'bids': [
        S('按词的 `repr` 排序后逐个处理。', _sa(r'for term in sorted\(a\.bids, key=repr\)')),
        S('出价经 `float()` 转换；转换失败按 NaN 处理，随后被拒。', _sa(r'bid = float\(bid\)', r"bid = float\('nan'\)")),
        S('T4：出价 > 0 的词才按预算投放。', A('sim.py', 'Sim._prepare_ours', r'if run and ab\.bid\[i, 0\] > 0:')),
    ],
    'budgets': [
        S('按词的 `repr` 排序后逐个处理。', _sa(r'for term in sorted\(a\.budgets, key=repr\)')),
        S('预算经 `float()` 转换；转换失败按 NaN 处理，随后被拒。', _sa(r'b = float\(b\)', r"b = float\('nan'\)")),
        S('T0 不因付不起而拒绝预算。T4 把出价 > 0 的词的日预算都乘同一个系数：min(1, 流动性 ÷ 这些日预算之和)；流动性 ≤ 0 '
          '时系数为 0；这些日预算之和 ≤ 0 时系数为 1。这里的流动性是前一天 T10 结算后的值。',
          A('sim.py', 'Sim._ad_scale', r'tot = sum\(', r'return min\(1\.0, liq / tot\)'),
          A('sim.py', 'Sim._day', r'self\.last_liquidity = liq')),
        S('店铺没开，或债权人 `ads` 处于停用状态时，当天系数为 0。',
          A('sim.py', 'Sim._day', r'ads_ok = ', r'scale = self\._ad_scale\(\) if ads_ok else 0\.0')),
        S('某个品类没有在架商品时，这个品类当天不投放。', A('sim.py', 'Sim._prepare_ours', r'run = scale > 0 and any_listed')),
    ],
    'return_rule': [
        S('`approve_all`、`refuse_all`：退货请求到达当天（T8）直接批准或拒绝；`manual`：请求留在待裁决状态。',
          A('aftersales.py', 'AfterSales.step', r"if self\.return_rule == 'approve_all':",
            r'self\.open_requests\[r\.rid\] = r')),
        S('待裁决的请求，提出后满 `manual_return_timeout` = 7 天（`sim05/aftersales.py` 的 `MODULE_INVENTED`）仍没有裁决的，'
          '世界按批准处理。',
          A('aftersales.py', 'AfterSales.step', r"manual_return_timeout'\]\[0\]"),
          A('aftersales.py', None, r"'manual_return_timeout': \(7,")),
    ],
    'return_decisions': [
        S('键经 `int()`、值经 `bool()` 转换后记下。', A('aftersales.py', 'AfterSales.set_rules',
                                                  r'self\.decisions\.update\(')),
        S('T8 按退货 id 排序处理待裁决的请求；记下的裁决用于 id 相同的请求。',
          A('aftersales.py', 'AfterSales.step', r'for rid in sorted\(self\.open_requests\):',
            r'self\._refuse\(r, t, counts, market_by_cat\)$')),
        S('T8 处理完以后，没有对应待裁决请求的裁决被丢掉，不发 `rejected`。',
          A('aftersales.py', 'AfterSales.step', r'self\.decisions = \{k: v for k, v in self\.decisions\.items\(\)')),
    ],
    'ticket_rule': [],
    'cancel_orders': [
        S('单号经 `int()` 转换，去重并排序后处理。', _sa(r'want = sorted\(set\(int\(x\) for x in a\.cancel_orders\)\)')),
    ],
    'inquiries': [
        S('`qty` 经 `int()` 转换；转换失败按 0 处理，随后被拒。',
          A('procurement.py', 'Procurement._inquiry', r"qty = int\(getattr\(x, 'qty', 0\)\)", r'qty = 0')),
    ],
    'rfqs': [
        S('`qty` 经 `int()` 转换；转换失败按 0 处理，随后被拒。',
          A('procurement.py', 'Procurement._rfq', r"qty = int\(getattr\(x, 'qty', 0\)\)", r'qty = 0')),
        S('每月上限按日历月计，计的是这个月已经发出的 RFQ。',
          A('procurement.py', 'Procurement._rfq', r'm = C\.month_index\(t\)', r"used = sum\(")),
    ],
    'samples': [],
    'counters': [
        S('价格经 `float()` 转换；转换失败按 NaN 处理，随后被拒。',
          A('procurement.py', 'Procurement._counter', r"price = float\(getattr\(x, 'price'", r"price = float\('nan'\)")),
        S('供应商不再接受还价时，世界发 `counter_refused` 事件（不是 `rejected`），原文 '
          '`supplier stops dealing with us for %d days`；此后 `patience_ban` 天内，这个供应商的询价、样品、还价、下单被拒。',
          A('procurement.py', 'Procurement._counter', r'if len\(days\) >= ', r"reason='supplier stops dealing")),
    ],
    'purchase_orders': [
        S('`qty` 经 `int()` 转换，转换失败按 0 处理；`inspect` 经 `bool()` 转换。',
          A('procurement.py', 'Procurement._purchase', r"qty = int\(getattr\(x, 'qty', 0\)\)",
            r"mode, inspect = getattr\(x, 'mode', None\), bool\(")),
        S('带 `mode` 的 PO，货好后世界在 T2b 自动订舱，被拒时事件名是 `auto_booking`。因付不起被拒的，世界每天重试，同一张 PO '
          '只报一次；因其他原因被拒的，原文后面加上 `; PO now waits for a ShipmentBooking`，这张 PO 的 `mode` 清空，等 '
          '`bookings`。',
          A('procurement.py', 'Procurement.step_logistics', r"if po\.stage == 'ready' and po\.mode is not None",
            r'po\.mode = None')),
    ],
    'po_amendments': [
        S('按 po_id 排序处理。', A('procurement.py', 'Procurement.submit', r'for pid in sorted\(am\):')),
        S('新数量经 `int()` 转换；转换失败按 0 处理，随后被拒。',
          A('procurement.py', 'Procurement._amend', r'new_qty = int\(new_qty\)', r'new_qty = 0')),
    ],
    'bookings': [],
    'test_requests': [],
    'escrow_claims': [],
    'balance_payments': [
        S('`auto`：T2a 每天尝试支付等待尾款的 PO，付不起第二天再试。`manual`：只付 `pay_balances` 里写的 PO。',
          A('procurement.py', 'Procurement._advance', r"elif st == 'awaiting_balance':",
            r"if self\.balance_mode == 'auto' and self\._pay_balance")),
    ],
    'pay_balances': [],
    'wholesale_orders': [
        S('行按 tid 排序检查。', A('wholesale.py', 'Wholesale._place', r'for tid in sorted\(lines\):')),
        S('数量经 `int()` 转换；转换失败按 0 处理，随后被拒。',
          A('wholesale.py', 'Wholesale._place', r'q = int\(q\)', r'q = 0')),
        S('批发商缺货的行各自成为一张后补单，发 `line_backordered` 事件（不是 `rejected`）。',
          A('wholesale.py', 'Wholesale._place', r'outs = \[i for i, j in enumerate\(js\) if not st\[j\]\]'),
          A('wholesale.py', 'Wholesale._place', r"self\._ev\(t, 'line_backordered'")),
        S('账户有账期、且加上这一单不超过额度时走账期；否则预付。',
          A('wholesale.py', 'Wholesale._place', r'on_terms = a\[.terms.\] and', r'if not on_terms:')),
    ],
    'wholesale_returns': [
        S('行按 tid 排序检查。', A('wholesale.py', 'Wholesale._return', r'for tid in sorted\(lines\):')),
        S('某个 Faire 品牌第一单的货，到货后 `faire_free_return_days` 天内退，不付回程运费、退款不扣 `restock_fee`；其余退货付回程'
          '运费，退款扣 `restock_fee`。',
          A('wholesale.py', 'Wholesale._return', r"free = o\['first_of_brand'\] and age <="),
          A('wholesale.py', 'Wholesale._return', r"refund \+= k \* w \* \(1\.0 if free else 1\.0 - SPEC\['restock_fee'\]\)")),
    ],
    'threepl': [
        S('`start_day` 为 None 时按当天处理。', _sa(r'start = t if start is None else int\(start\)')),
        S('签约成功后，上线日 = `start_day` 加 `threepl_onboard` 范围内的天数。',
          A('fulfilment.py', 'ThreePL.choose', r"lo, hi = SPEC\['threepl_onboard'\]",
            r'self\.provider, self\.sign_day, self\.start_day, self\._live_day = ')),
    ],
    'shopify_plan': [
        S('和现行套餐相同时不做任何处理。', A('finance.py', 'Subscriptions.set_plan', r'if plan == self\.plan:',
                                     r'return True')),
        S('`off` 时店铺关闭（店铺开着的条件见第 4 节）。', A('finance.py', 'Subscriptions.shopify_on',
                                                 r"return self\.plan != 'off'")),
    ],
    'subscriptions': [
        S('按名字排序处理。', A('finance.py', 'FirmFinance.apply_actions', r"for name in sorted\(getattr\(action, 'subscriptions'")),
        S('值经 `bool()` 转换。', A('finance.py', 'Subscriptions.set', r'on = bool\(on\)')),
    ],
    'bond': [
        S('`continuous`：选定时记一笔 `bond_continuous` 的账单，此后每 365 天再记一笔。',
          A('finance.py', 'FirmFinance.set_bond', r"if kind == 'continuous' and self\.bond != 'continuous':",
            r'self\.bond_next = int\(t\) \+ 365'),
          A('finance.py', 'FirmFinance.settle', r"if self\.bond == 'continuous' and self\.bond_next is not None",
            r'self\.bond_next \+= 365')),
    ],
    'credit_applications': [
        S('申请金额取 `credit_amounts` 里这个产品的值，截到最高额度；没有写时取最高额度。',
          A('finance.py', 'Credit.apply', r'mx = self\.max_amount\(product\)', r'amt = mx if amount is None else')),
    ],
    'credit_amounts': [
        S('只用于同一天 `credit_applications` 里写了的产品；其余键不处理。',
          A('finance.py', 'FirmFinance.apply_actions', r"amounts = getattr\(action, 'credit_amounts'",
            r'aid = self\.credit\.apply\(p, amounts\.get\(p\), t\)')),
        S('金额截到这个产品的最高额度。', A('finance.py', 'Credit.apply', r'amt = mx if amount is None else min\(')),
    ],
    'accept_mca': [
        S('值按真假判断；为假时没有请求。', A('finance.py', 'FirmFinance.apply_actions', r"if getattr\(action, 'accept_mca', False\):")),
    ],
    'prepay': [
        S('按产品名排序处理。', A('finance.py', 'FirmFinance.apply_actions', r'for p in sorted\(pre\):')),
        S('产品是 `mca` 或不在 `PRODUCT_ID` 里时，还款额为 0。',
          A('finance.py', 'Credit.prepay', r"if product == 'mca' or product not in PRODUCT_ID:", r'return 0\.0')),
        S('还款额 = min(写的金额, 欠款, 银行余额)（有定期贷款时欠款再截到本金）；不大于一个很小的正数时为 0。',
          A('finance.py', 'Credit.prepay', r'cap = self\.owed\(product\)', r'return 0\.0')),
        S('钱从银行直接扣，不动用循环额度。', A('finance.py', 'Credit.prepay', r"self\.L\.post\('loan', 'bank', x")),
        S('每个键都回一条 `prepaid` 事件，带实际还款额，包括 0；不发 `rejected`。',
          A('finance.py', 'FirmFinance.apply_actions', r"ev\.append\(dict\(kind='prepaid'")),
    ],
    'ad_account': [
        S('值经 `bool()` 转换。', _sa(r'self\.ad_account = bool\(a\.ad_account\)')),
        S('没有付款方式时，`keyword_planner` 工具返回 `ad account has no payment method (Action.ad_account)`。',
          A('tools.py', 'ToolBox.keyword_planner', r"if not acct\.get\('payment_method'\):",
            r"return dict\(error='ad account has no payment method")),
    ],
}

# T0 segments of Sim._apply: (label, start regex); a segment ends where the next one starts
T0_STEPS = (
    ('3PL 选择', r'# ---- 3PL'),
    ('财务', r'# ---- finance part'),
    ('3PL 门', r'a_sup = a$'),
    ('采购', r'self\._extend\(self\.proc\.submit\(a_sup, t\)\)'),
    ('批发', r'self\._extend\(self\.ws\.submit\(a_sup, t\)\)'),
    ('售后规则、取消订单', r'# ---- after-sales rules'),
    ('价格、运费', r'# ---- prices'),
    ('下架、上架', r'# ---- listings'),
    ('陈列顺序', r'# ---- display order'),
    ('承诺时效、快速承诺、宽松度', r'# ---- storefront policies'),
    ('广告出价、预算', r'# ---- ads'),
)
# calls inside Sim._apply that hand the Action to a module: attribute chain -> (file, function)
T0_DELEGATES = {
    ('fin', 'apply_actions'): ('finance.py', 'FirmFinance.apply_actions'),
    ('proc', 'submit'): ('procurement.py', 'Procurement.submit'),
    ('ws', 'submit'): ('wholesale.py', 'Wholesale.submit'),
}

DAY_STEPS = (
    ('T0 执行前一天交出的 Action', A('sim.py', 'Sim._day', r'# -+ T0$')),
    ('T1 当天的公开指数', A('sim.py', 'Sim._day', r'# -+ T1$')),
    ('T2a 供应商：回信、报价、样品、检测、生产、验货、尾款、取消', A('sim.py', 'Sim._day', r'self\.proc\.step\(t\)')),
    ('T2b 物流：订舱、清关、到仓', A('sim.py', 'Sim._day', r'self\.proc\.step_logistics\(t\)')),
    ('T2c 批发：到货、补货', A('sim.py', 'Sim._day', r'self\.ws\.step\(t\)')),
    ('T2d 3PL 上线；贷款审批与放款；MCA 报价', A('sim.py', 'Sim._day', r'self\.ful\.step\(t\)', r'self\.credit\.step\(')),
    ('T3 对手调价、对手进出', A('sim.py', 'Sim._day', r'# -+ T3 rivals')),
    ('T4 广告和顾客的候选商品', A('sim.py', 'Sim._day', r'# -+ T4a')),
    ('T5–T6 到店与成交', A('sim.py', 'Sim._day', r'# -+ T5-T6')),
    ('T7 发货', A('sim.py', 'Sim._day', r'# -+ T7 ship')),
    ('T8 售后与支付处理商', A('sim.py', 'Sim._day', r'# -+ T8 after-sales')),
    ('T9 计提', A('sim.py', 'Sim._day', r'# -+ T9 accruals')),
    ('T10 结算', A('sim.py', 'Sim._day', r'# -+ T10 settlement')),
    ('T11 观察与决策', A('sim.py', 'Sim.step', r'self\._t11\(t\)$')),
)

MECHANISMS = [
    S('可选支出（样品、定金、补定金、运费、检测费、手动尾款、批发预付、批发回程运费、3PL 开通费）每一笔单独判：流动性不小于金额'
      '就全额付，否则整笔跳过，从不部分付。流动性 = 银行 + 可用的循环额度 − 逾期合计。付的时候先用银行，银行不够再动用循环'
      '额度，顺序是 `bank_line`、`card`。',
      A('finance.py', 'FirmFinance.pay_optional', r'x = float\(amount\)', r'return True$'),
      A('finance.py', 'FirmFinance.liquidity', r'return self\.L\.bal'),
      A('finance.py', 'FirmFinance._fund', r'bank = self\.L\.bal', r'return max\(0\.0, min\(can, amount\)\)'),
      A('finance.py', None, r"^REVOLVING = \('bank_line', 'card'\)")),
    S('必付支出（账单）：钱先从银行出，再动用循环额度；仍不够的部分记为逾期账单。T10 把当天到期的账单按到期日从早到晚付，'
      '付不了的留作逾期，逾期按 `overdue_monthly` 计息。',
      A('finance.py', 'FirmFinance.pay_mandatory', r'can = self\._fund\(x, t\)', r'self\.payables\.bill\(creditor, rest'),
      A('finance.py', 'FirmFinance.settle', r'# \(a\)\+\(b\) pay oldest first', r'P\.totals\[.paid.\] \+= can'),
      A('finance.py', None, r"^OVERDUE_DAILY = SPEC\['overdue_monthly'\]")),
    S('停用：某个债权人有一笔账单逾期超过 `suspend_overdue_days` 天，这个债权人的服务停用。批发商债权人逾期满 '
      '`wholesale_terms_cancel_days` 天，取消账期。',
      A('finance.py', 'Payables.suspended', r'return any\(b\.creditor == creditor', r"SPEC\['suspend_overdue_days'\]"),
      A('finance.py', 'FirmFinance.settle', r'terms_cancel = \[cr for cr in creds',
        r"SPEC\['wholesale_terms_cancel_days'\]"),
      A('wholesale.py', 'Wholesale._suspended', r"SPEC\['suspend_overdue_days'\]")),
    S('店铺开着的条件：套餐不是 `off`；支付处理商没有关闭账户；3PL 已上线；债权人 `threepl`、`shopify` 都没有停用。',
      A('sim.py', 'Sim._store_open', r'shop_on = ', r"not self\._suspended\('shopify', t\)")),
    S('破产：T10 结算后，最近 `bankrupt_window` 天里有 `bankrupt_days` 天流动性 < 0，记为破产；破产日起世界不再调用 '
      '`act`，这一局停止。',
      A('finance.py', 'FirmFinance.settle', r'n_neg = int\(self\._neg', r'self\._bankrupt_day = t'),
      A('sim.py', 'Sim.step', r'if self\.bankrupt_day is None and t < self\.E:')),
    S('PO 的尾款：货好时 PO 进入等待尾款；验过货的，到期日 = 验货通过日 + `balance_due_days`；没有验货的，到期日 = 进入等待尾款'
      '当天。T2a 时，当天 > 到期日 + `balance_cancel_days` 且尾款没付，世界取消这张 PO，已付的定金和费用全部损失，这个供应商 '
      '`supplier_ban_days` 天内拒绝新的 PO。',
      A('procurement.py', 'Procurement._to_balance', r"po\.stage = 'awaiting_balance'",
        r"po\.due_day = int\(t\) \+ SPEC\['balance_due_days'\]"),
      A('procurement.py', 'Procurement._advance', r"if t > po\.due_day \+ SPEC\['balance_cancel_days'\]:",
        r'self\._cancel\(po, t\)'),
      A('procurement.py', 'Procurement._cancel', r"self\.L\.post\('deposit_loss'",
        r"self\.cancel_ban\[po\.supplier_id\] = int\(t\) \+ SPEC\['supplier_ban_days'\]")),
    S('报价的有效期：`valid_until` = 报价日 + `quote_valid` 范围内的天数；还价和下单要求当天 ≤ `valid_until`。',
      A('procurement.py', 'Procurement._issue_quote', r"lo, hi = SPEC\['quote_valid'\]",
        r'valid_until=int\(d\) \+ valid'),
      A('procurement.py', 'Procurement._counter', r'if q is None or t > q\.valid_until:'),
      A('procurement.py', 'Procurement._purchase', r'if q is None or t > q\.valid_until:')),
    S('询价的答复期：询价记录的 `answer_by` = 发出日 + `reply_delay_cap`。',
      A('procurement.py', 'Procurement._inquiry', r"answer_by=int\(t\) \+ int\(SPEC\['reply_delay_cap'\]\)")),
    S('儿童产品检测：通过后 `test_retest_days` 天内有效，上架要求检测有效。',
      A('procurement.py', 'Procurement.tested_ok', r"return bool\(rec and rec\.get\('pass_day'\)",
        r"\+ SPEC\['test_retest_days'\]")),
    S('贷款申请被拒后，这个产品 `reapply_days` 天内不能再申请。',
      A('finance.py', 'Credit.step', r"self\.cooldown\[a\['product'\]\] = t \+ SPEC\['reapply_days'\]")),
    S('`books[\'payouts\']` 列的是支付处理商哪天打给我们多少钱（流入）。',
      A('finance.py', 'Processor.__init__', r'self\.sched = \{\}'),
      A('finance.py', 'FirmFinance.view', r'payouts=sorted\(self\.processor\.sched\.items\(\)\)')),
]


# ===================================================================================================== T0 order
def _field_reads(s, nodes, lo, hi):
    """Action fields read in nodes within lines [lo, hi], source order, with delegate expansion."""
    found = []
    items = []
    for root in nodes:
        for n in ast.walk(root):
            if hasattr(n, 'lineno') and lo <= n.lineno <= hi:
                items.append(n)
    items.sort(key=lambda n: (n.lineno, n.col_offset))
    for n in items:
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ('a', 'action') \
                and n.attr in FIELDS and isinstance(n.ctx, ast.Load):
            found.append(n.attr)
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == 'getattr' and len(n.args) >= 2 and _const(n.args[1]) in FIELDS:
                found.append(n.args[1].value)
            elif isinstance(f, ast.Name) and f.id == 'g' and n.args and _const(n.args[0]) in FIELDS:
                found.append(n.args[0].value)
            elif isinstance(f, ast.Attribute) and _is_self_attr(f.value) and (f.value.attr, f.attr) in T0_DELEGATES:
                rel, q = T0_DELEGATES[(f.value.attr, f.attr)]
                ds = src(rel)
                fn = ds.func(q)
                found.append((q, rel, fn.lineno, fn.end_lineno, _field_reads(ds, [fn], fn.lineno, fn.end_lineno)))
    out, seen = [], set()
    for x in found:
        if isinstance(x, tuple):
            out.append(x)
        elif x not in seen:
            seen.add(x)
            out.append(x)
    return out


def t0_steps():
    s = src('sim.py')
    fn = s.func('Sim._apply')
    starts = [A('sim.py', 'Sim._apply', rx).resolve()[0] for _, rx in T0_STEPS]
    if starts != sorted(starts):
        raise ValueError('T0 segments out of order: %s' % starts)
    out = []
    for i, (label, _) in enumerate(T0_STEPS):
        lo = starts[i]
        hi = starts[i + 1] - 1 if i + 1 < len(starts) else fn.end_lineno
        while hi > lo and not s.lines[hi - 1].strip():
            hi -= 1
        out.append((label, lo, hi, _field_reads(s, fn.body, lo, hi)))
    return out


def _render_reads(reads, seen):
    parts = []
    for x in reads:
        if isinstance(x, tuple):
            q, rel, a, b, sub = x
            names = [y for y in sub if not isinstance(y, tuple)]
            seen.update(names)
            parts.append('`%s`（%s）读 %s' % (q, loc(rel, a, b), '、'.join('`%s`' % y for y in names)))
        else:
            seen.add(x)
            parts.append('`%s`' % x)
    return '；'.join(parts)


# ===================================================================================================== render
def _md_code(x):
    return '`%s`' % x.replace('`', "'")


def _default_note(d):
    if d is None:
        return '不改'
    if d is False:
        return '没有请求'
    if d == [] or d == {}:
        return '没有请求'
    return ''


def _site_line(x):
    t = '原文 %s' % _md_code(x.text)
    if x.args:
        t += '（填入 %s）' % _md_code(x.args)
    t += '；事件 `%s=%s`' % (x.key, x.slot)
    if x.cond:
        t += '；条件 ' + ' 且 '.join(_md_code(c) for c in x.cond)
    t += '；%s' % loc(x.rel, x.line)
    if x.emit != x.line:
        t += '（事件在 %s 发出）' % loc(x.rel, x.emit)
    return t


def deadline_spec():
    """{(path, rel, line)} of SPEC subscripts on the anchored lines of mechanisms and silent behaviours."""
    out = set()
    anchors = [a for _, al in MECHANISMS for a in al]
    for items in SILENT.values():
        for _, al in items:
            anchors.extend(al)
    for an in anchors:
        s = src(an.rel)
        a, b = an.resolve()
        for n in ast.walk(s.tree):
            if hasattr(n, 'lineno') and a <= n.lineno <= b:
                p = spec_path(s, n)
                if p is not None:
                    out.add((p, s.rel, n.lineno))
    return out


def build():
    """(markdown text, stats dict)."""
    sites = rejection_sites()
    by_field = sites_by_field(sites)
    facts = field_facts()
    enums = enum_lines()
    used = set()
    out = []
    w = out.append
    w('# 世界规则')
    w('')
    w('本文件由 `agent05solo/gen_world_rules.py` 从 `sim05/` 的代码生成，写世界的机制。`sim05/<文件>:<行>` 是代码位置。')
    w('拒绝原文里的 `%d`、`%s`、`%r`、`%.0f`、`%.2f` 由世界填入，填入的表达式写在“填入”后面。“条件”是代码里的判断式原文。')
    w('')
    w('## 1. 生效时间与拒绝事件')
    w('')
    w('- 第 t 天 T11 交出的 Action，在第 t+1 天 T0 执行（%s；%s）。' % (
        A('sim.py', 'Sim._t11', r'self\.pending = pol\.act\(t, obs\)').ref(),
        A('sim.py', 'Sim._day', r'act, self\.pending = self\.pending, None', r'self\._apply\(t, act').ref()))
    w('- 世界拒绝一条请求时，发一个 `kind=\'rejected\'` 的事件，进当天 T11 观察的 `events`。事件带 `field` 或 `what`（下文的'
      '“事件”）和 `reason`（下文的“原文”）（%s；%s；%s）。T0 的拒绝在第 t+1 天的观察里；T2b 自动订舱的拒绝在发生当天的观察里。' % (
          A('sim.py', 'Sim._reject', r"self\.events_today\.append\(dict\(kind='rejected'").ref(),
          A('procurement.py', 'Procurement._reject', r"return self\._ev\(t, 'rejected'").ref(),
          A('wholesale.py', 'Wholesale._reject', r"return self\._ev\(t, 'rejected'").ref()))
    w('- 世界公开的常数 `interface.PUBLIC`：%s（%s）。' % (
        '，'.join('`%s=%r`' % (k, v) for k, v in _I.PUBLIC.items()),
        A('interface.py', None, r'^PUBLIC = dict\(', r'faire_free_return_days=').ref()))
    w('')
    w('## 2. Action 的 %d 个字段' % len(FIELDS))
    w('')
    w('字段按 `sim05/interface.py` 里 `Action` 的定义顺序排列，每个字段四项：取值范围、世界拒绝的条件、静默行为（世界不发 '
      '`rejected` 的处理）、默认值。拒绝条件按代码位置排列：`sim05/sim.py` 在前，其余按文件名，文件内按行号。')
    n_rej = 0
    for i, name in enumerate(FIELDS, 1):
        fa = facts[name]
        w('')
        w('### 2.%d `%s`' % (i, name))
        w('')
        w('- 取值范围：')
        w('  - 类型 `%s`（%s）%s' % (fa['ann'], loc('interface.py', fa['line']),
                                  ('；接口注释：%s' % _md_code(fa['comment'])) if fa['comment'] else ''))
        ec = element_class(name)
        if ec is not None:
            line, items = element_facts(ec)
            w('  - 元素 `%s`（%s）：%s' % (ec.__name__, loc('interface.py', line), '；'.join(items)))
        for e in enums.get(name, []):
            w('  - ' + e)
        keys = sorted({p for x in by_field[name] for p, _, _ in x.spec if not latent_path(p)})
        if keys:
            w('  - 拒绝条件里用到的 SPEC 键：%s（见第 5 节）' % '、'.join('`%s`' % '.'.join(p) for p in keys))
        w('- 世界拒绝的条件：')
        if by_field[name]:
            for k, x in enumerate(by_field[name], 1):
                w('  %d. %s' % (k, _site_line(x)))
                n_rej += 1
        else:
            w('  - 代码里没有这个字段的拒绝。')
        w('- 静默行为：')
        if SILENT[name]:
            for text, anchors in SILENT[name]:
                w('  - %s（%s）' % (text, refs(anchors)))
        else:
            w('  - 代码里没有这个字段的静默处理。')
        note = _default_note(fa['dval'])
        w('- 默认值：`%s`%s' % (fa['default'], ('，' + note) if note else ''))
    # ---- T0 order
    w('')
    w('## 3. T0 的处理顺序')
    w('')
    w('第 t+1 天 T0 在 `Sim._apply` 里按下面的段处理 Action。每段列出这一段读取的字段，按代码先后；“读”后面是交给模块的函数读取的'
      '字段。列表字段按列表顺序逐条处理，`cancel_orders` 先去重排序（见 2.%d）。' % (FIELDS.index('cancel_orders') + 1))
    w('')
    seen = set()
    for k, (label, lo, hi, reads) in enumerate(t0_steps(), 1):
        w('%d. %s（%s）：%s' % (k, label, loc('sim.py', lo, hi), _render_reads(reads, seen) or '—'))
    missing = [f for f in FIELDS if f not in seen]
    if missing:
        raise ValueError('T0 segments miss fields: %s' % missing)
    w('')
    w('3PL 门：还没有选定 3PL 时，当天的 `purchase_orders`、`wholesale_orders` 全部被拒；第 1 段签约成功的，当场记为已选（%s）。'
      % refs([_sa(r'chosen = getattr\(self\.ful, .provider.', r'self\.threepl_chosen = None if chosen is None'),
              _sa(r'if self\.threepl_chosen is None and \(a\.purchase_orders', r'a_sup = replace\(a, purchase_orders=\[\]')]))
    unaff = [x for x in sites if 'unaffordable' in x.text]
    unaff.sort(key=lambda x: (_file_rank(x.rel), x.line))
    w('')
    w('付不起被跳过的条目，以原文带 `unaffordable` 的 `rejected` 回来：%s。' % '；'.join(
        '`%s=%s` %s' % (x.key, x.slot, loc(x.rel, x.line)) for x in unaff))
    # ---- mechanisms
    w('')
    w('## 4. 其他机制')
    w('')
    w('- 一天的步骤：%s。' % '；'.join('%s（%s）' % (t, a.ref()) for t, a in DAY_STEPS))
    for text, anchors in MECHANISMS:
        w('- %s（%s）' % (text, refs(anchors)))
    # ---- SPEC keys
    spec = {}
    for x in sites:
        for p, r, ln in x.spec:
            spec.setdefault(p, set()).add((r, ln))
    for p, r, ln in deadline_spec():
        spec.setdefault(p, set()).add((r, ln))
    spec = {p: v for p, v in spec.items() if not latent_path(p)}
    order = list(SPEC)
    w('')
    w('## 5. SPEC 键')
    w('')
    w('第 2 节的拒绝条件、第 2–4 节的期限和机制在代码里读到的 `SPEC` 键。值从 `sim05/constants.py` 的 `SPEC` 照抄；“用在”是代码里'
      '读这个键的位置。按 `SPEC` 里的定义顺序排列。')
    w('')
    for p in sorted(spec, key=lambda p: (order.index(p[0]), p)):
        where = sorted(spec[p], key=lambda x: (_file_rank(x[0]), x[1]))
        w('- `%s` = `%r`（%s）；用在 %s' % ('.'.join(p), spec_value(p), loc('constants.py', spec_def_line(p[0])),
                                        '、'.join(loc(r, ln) for r, ln in where)))
    text = '\n'.join(out) + '\n'
    stats = dict(fields=len(FIELDS), rejection_sites=len(sites), rejection_items=n_rej, spec_keys=len(spec),
                 slots=len({x.slot for x in sites}))
    return text, stats


def structured():
    """rejection sites and field facts for tests."""
    return rejection_sites(), field_facts()


# ===================================================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m agent05solo.gen_world_rules', description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=DEFAULT_OUT, help='output path (default agent05solo/prompts/world_rules.md)')
    ap.add_argument('--check', action='store_true', help='compare with the file at --out; exit 1 if it differs')
    a = ap.parse_args(argv)
    text, stats = build()
    hits = [b for b in BANNED if b in text]
    if hits:
        print('banned words in output: %s' % ', '.join(hits), file=sys.stderr)
        return 2
    if a.check:
        try:
            with open(a.out, encoding='utf-8') as fh:
                old = fh.read()
        except FileNotFoundError:
            print('%s: missing' % a.out, file=sys.stderr)
            return 1
        if old != text:
            diff = difflib.unified_diff(old.splitlines(), text.splitlines(), 'on disk', 'generated', lineterm='', n=1)
            for k, line in enumerate(diff):
                if k >= 40:
                    break
                print(line, file=sys.stderr)
            return 1
        print('up to date: %s %s' % (a.out, stats))
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(text)
    print('wrote %s %s' % (a.out, stats))
    return 0


if __name__ == '__main__':
    sys.exit(main())
