"""The replica head's predictions_to_lanes (libs/clrbezier/bezierformer.py), lifted out of the class so the tests
run without mmdet: the dump's meta names this class as decode_cls."""
import ast
import os.path as osp

import numpy as np
import torch

from libs.utils.lane_utils import Lane

REPO = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
_src = osp.join(REPO, "libs", "clrbezier", "bezierformer.py")
_tree = ast.parse(open(_src).read())
_cls = next(n for n in _tree.body if isinstance(n, ast.ClassDef) and n.name == "BezierFormerHead")
_fn = next(n for n in _cls.body if isinstance(n, ast.FunctionDef) and n.name == "predictions_to_lanes")
_ns = {}
exec(compile(ast.Module(body=[_fn], type_ignores=[]), _src, "exec"), dict(torch=torch, np=np, Lane=Lane), _ns)


class FakeHead:
    predictions_to_lanes = _ns["predictions_to_lanes"]
