"""Hash-bound V10 attention adapter; no data access, API calls, or training loop.

Only second unimodal attention probabilities are multiplied by AVT query gains.
The projection bias, residual paths, and the frozen source architecture are kept.
TensorFlow is imported lazily so provenance checks work outside the TF2.6 env.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import json
import linecache
import math
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V9_NOTEBOOK = ROOT / 'experiments/predictor/interpretation_study/pipeline.ipynb'
V9_CODE_SHA256 = '71c41e91e0a3dacb095d94f07513e5d263eb34b92857aa7c2ea8271de1cd64d5'
CONDITIONS = ('R0', 'RL_DESC', 'RJ_DESC', 'HJ_DESC', 'RJ_NUM', 'H_IDENTITY')
INPUT_ORDER = ('A', 'V', 'T', 'position_ids', 'gains')
RL_INPUT_ORDER = ('A', 'V', 'T', 'position_ids', 'descriptor', 'eligibility')


def source_definition():
    notebook = json.loads(V9_NOTEBOOK.read_text())
    cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    actual = hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest()
    if actual != V9_CODE_SHA256:
        raise ValueError('The frozen V9 model source changed')
    matches = [ast.get_source_segment(source, node) for source in cells
               for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == 'build_model']
    if len(matches) != 1:
        raise ValueError('Expected exactly one audited build_model definition')
    return matches[0]


def build_reference_model(seed, cross_modal=True, learning_rate=0.0002, dropout=0.5):
    """Execute only the source build_model declaration, never notebook cells."""
    scope = {'np': np}
    _compile_definition(source_definition(), scope, 'reference')
    return scope['build_model'](seed, cross_modal=cross_modal,
                                learning_rate=learning_rate, dropout=dropout)


def _compile_definition(source, scope, variant):
    # Autograph/inspect must see Python rather than the notebook's JSON lines.
    # This is an in-memory source entry; it never modifies the frozen notebook.
    filename = '<hique_v10_' + variant + '_' + hashlib.sha256(source.encode()).hexdigest()[:16] + '>'
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(source, filename, 'exec'), scope)


def gain_attention_class():
    """TF2.6 MHA with gains applied to probabilities before value aggregation.

    Private projection names are intentionally tied to the baseline TF2.6 API.
    Keeping the class's Keras base name also preserves all existing weight paths.
    """
    import tensorflow as tf

    if not tf.__version__.startswith('2.6.'):
        raise RuntimeError('The frozen attention adapter requires TensorFlow 2.6.x')

    class GainMultiHeadAttention(tf.keras.layers.MultiHeadAttention):
        def call(self, query, value, key=None, attention_mask=None,
                 return_attention_scores=False, training=None, gain=None):
            if gain is None:
                return super().call(query, value, key=key, attention_mask=attention_mask,
                                    return_attention_scores=return_attention_scores,
                                    training=training)
            if not self._built_from_signature:
                self._build_from_signature(query=query, value=value, key=key)
            key = value if key is None else key
            projected_query = self._query_dense(query)
            projected_key = self._key_dense(key)
            projected_value = self._value_dense(value)
            projected_query = tf.multiply(projected_query,
                                          1.0 / math.sqrt(float(self._key_dim)))
            scores = tf.einsum(self._dot_product_equation, projected_key, projected_query)
            probabilities = self._masked_softmax(scores, attention_mask)
            gain = tf.cast(gain, probabilities.dtype)
            # [batch, heads, query, key] * [batch, 1, query, 1].
            scaled = probabilities * gain[:, None, :, None]
            dropped = self._dropout_layer(scaled, training=training)
            context = tf.einsum(self._combine_equation, dropped, projected_value)
            output = self._output_dense(context)
            return (output, scaled) if return_attention_scores else output

    GainMultiHeadAttention.__name__ = 'MultiHeadAttention'
    return GainMultiHeadAttention


def _router_inputs(condition, seed, descriptor_dim):
    import tensorflow as tf

    layers = tf.keras.layers
    if condition != 'RL_DESC':
        supplied = layers.Input((85, 3), dtype='float32', name='gains')
        if condition in ('R0', 'H_IDENTITY'):
            return tf.ones_like(supplied), [supplied]
        return supplied, [supplied]
    descriptor = layers.Input((85, descriptor_dim), dtype='float32', name='descriptor')
    eligibility = layers.Input((85,), dtype='float32', name='eligibility')
    # This mask is independent of Jev response status. It also prevents removed
    # augmentation slots from affecting the gate or its parameter gradients.
    safe = tf.where(eligibility[:, :, None] > .5, descriptor, tf.zeros_like(descriptor))
    hidden = layers.Dense(32, activation='relu', name='router_hidden',
                          kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 7001))(safe)
    logits = layers.Dense(3, name='router_logits',
                          kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 7002))(hidden)
    proposed = 3.0 * tf.nn.softmax(logits, axis=-1)
    gains = tf.where(eligibility[:, :, None] > .5, proposed, tf.ones_like(proposed))
    gains = layers.Lambda(lambda x: x, name='router_gain')(gains)
    return gains, [descriptor, eligibility]


def _adapted_definition():
    source = source_definition()
    replacements = (
        ('self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)',
         'self.att = _GainMultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)'),
        ('def call(self, inputs, training=None):',
         'def call(self, inputs, training=None, gain=None):'),
        ('attention, _ = self.att(inputs, inputs, return_attention_scores=True)',
         'attention, _ = self.att(inputs, inputs, return_attention_scores=True, gain=gain, training=training)'),
        ('positions = layers.Input((85,), dtype="int32", name="position_ids")',
         'positions = layers.Input((85,), dtype="int32", name="position_ids")\n'
         '    gains, router_inputs = _router_inputs(_condition, seed, _descriptor_dim)'),
        ('for features in embeddings:', 'for modality_index, features in enumerate(embeddings):'),
        ('features = TransformerBlock(4, 1, 4)(features)\n'
         '            features = TransformerBlock(4, 1, 4)(features)',
         'features = TransformerBlock(4, 1, 4)(features)\n'
         '            features = TransformerBlock(4, 1, 4)(features, gain=gains[:, :, modality_index])'),
        ('inputs=inputs + [positions], outputs=[prediction]',
         'inputs=inputs + [positions] + router_inputs, outputs=[prediction]'),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError('Audited source adapter pattern differs: ' + old[:80])
        source = source.replace(old, new, 1)
    # Parse before executing so malformed or unexpected edits fail immediately.
    ast.parse(source)
    return source


def shared_weight_map(model):
    """Independent copies of all non-router weights, keyed by exact Keras path."""
    result = {}
    for weight in model.weights:
        if weight.name.startswith(('router_hidden/', 'router_logits/')):
            continue
        if weight.name in result:
            raise ValueError('Duplicate weight path: ' + weight.name)
        result[weight.name] = weight.numpy().copy()
    return result


def set_shared_weights(model, values, include_head=True, require_all=True):
    copied = []
    for weight in model.weights:
        if weight.name.startswith(('router_hidden/', 'router_logits/')):
            continue
        if not include_head and weight.name.startswith('depression/'):
            continue
        if weight.name not in values:
            if require_all:
                raise ValueError('Missing shared weight: ' + weight.name)
            continue
        value = values[weight.name]
        if tuple(weight.shape) != tuple(value.shape):
            raise ValueError('Shared weight shape differs: ' + weight.name)
        weight.assign(value)
        copied.append(weight.name)
    return copied


@lru_cache(maxsize=8)
def _initial_weights(seed, learning_rate, dropout):
    cross = shared_weight_map(build_reference_model(seed, True, learning_rate, dropout))
    replacement = shared_weight_map(build_reference_model(seed, False, learning_rate, dropout))
    for name, value in cross.items():
        if not name.startswith('depression/'):
            if name in replacement:
                replacement[name] = value.copy()
    return cross, replacement


def build_model(condition, seed, descriptor_dim=768, learning_rate=0.0002, dropout=0.5):
    """Build an independently initialized, compiled experimental model.

    Fixed gains: inputs [A,V,T,position_ids,gains]. RL_DESC instead takes
    [A,V,T,position_ids,descriptor,eligibility]. No layer is frozen.
    R arms share the exact 12D head initialization; all arms share the original
    V10 24D architecture's trunk initialization. This is not checkpoint tuning.
    """
    import tensorflow as tf

    if condition not in CONDITIONS:
        raise ValueError('Unknown router condition: ' + str(condition))
    if not isinstance(descriptor_dim, int) or descriptor_dim < 1:
        raise ValueError('descriptor_dim must be a positive integer')
    cross_modal = condition in ('HJ_DESC', 'H_IDENTITY')
    common_cross, common_replacement = _initial_weights(int(seed), learning_rate, dropout)
    scope = {'np': np, '_GainMultiHeadAttention': gain_attention_class(),
             '_router_inputs': _router_inputs, '_condition': condition,
             '_descriptor_dim': descriptor_dim}
    _compile_definition(_adapted_definition(), scope, 'jev_adapter')
    model = scope['build_model'](seed, cross_modal=cross_modal,
                                learning_rate=learning_rate, dropout=dropout)
    set_shared_weights(model, common_cross if cross_modal else common_replacement)
    # Gate creation must not alter the subsequent batch-order random stream.
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    model._jev_condition = condition
    model._jev_source_sha256 = V9_CODE_SHA256
    return model


def parameter_report(model):
    router = sum(int(np.prod(w.shape)) for w in model.weights
                 if w.name.startswith(('router_hidden/', 'router_logits/')))
    blocks = [layer for layer in model.layers if type(layer).__name__ == 'TransformerBlock']
    return {'condition': model._jev_condition, 'total_parameters': model.count_params(),
            'router_parameters': router, 'backbone_parameters': model.count_params() - router,
            'classifier_width': int(model.get_layer('depression').input.shape[-1]),
            'unimodal_blocks': len(blocks), 'gain_modalities': list('AVT'),
            'gain_location': 'second unimodal MHA softmax probabilities before PV; output bias untouched',
            'input_order': list(model.input_names), 'v9_code_sha256': V9_CODE_SHA256}


def prediction_parity_report(expected, actual):
    """Report the original target and the explicit float32 implementation amendment.

    Graph optimization after the added probability multiplication can change the
    last float32 bit even though eager outputs and gradients are exactly equal.
    The original 1e-7 target is retained as an independently reported result.
    """
    expected, actual = np.asarray(expected), np.asarray(actual)
    if expected.shape != actual.shape or expected.ndim != 2 or expected.shape[1] != 2:
        raise ValueError('Expected matching participant-by-two probability arrays')
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError('Parity requires finite probability arrays')
    return {'original_atol': 1e-7, 'implementation_amendment_atol': 2e-7, 'rtol': 0.0,
            'passes_original_target': bool(np.allclose(expected, actual, atol=1e-7, rtol=0)),
            'passes_amended_target': bool(np.allclose(expected, actual, atol=2e-7, rtol=0)),
            'max_absolute_error': float(np.max(np.abs(expected - actual))),
            'argmax_identical': bool(np.array_equal(expected.argmax(1), actual.argmax(1))),
            'amendment_reason': 'float32 compiled-graph rounding after the gain multiplication; no change to eager calculations or gradients'}
