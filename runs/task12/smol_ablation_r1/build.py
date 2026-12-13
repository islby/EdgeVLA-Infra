"""Make PyTorch's implicit boolean cumsum promotion explicit before TRT parsing."""
from pathlib import Path
import subprocess
import onnx
from onnx import TensorProto, helper


def build(name):
    path = Path('..') / name
    model = onnx.load(path.with_suffix('.onnx'))
    nodes = model.graph.node
    constants = {n.output[0]: n.attribute[0].t.data_type for n in nodes if n.op_type == 'Constant'}
    for i, node in reversed(list(enumerate(nodes))):
        if node.op_type == 'CumSum' and constants.get(node.input[0]) == TensorProto.BOOL:
            output = node.name + '_int64'
            nodes.insert(i, helper.make_node('Cast', [node.input[0]], [output], to=TensorProto.INT64))
            node.input[0] = output
    onnx.checker.check_model(model, full_check=True)
    fixed = path.with_suffix('.checked.onnx')
    onnx.save(model, fixed)
    with path.with_suffix('.log').open('w') as log:
        subprocess.run(['/usr/bin/trtexec', f'--onnx={fixed}', f'--saveEngine={path}.plan',
                        '--skipInference'], stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    for variant in ('plain', 'projected'):
        build(variant)
