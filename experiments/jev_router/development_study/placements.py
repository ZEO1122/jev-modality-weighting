"""Preparation-only gain attachment variants for the audited HiQuE model.

All variants use AVT inputs and the same no-cross, 12D classification head.
This module does not load participant data, extract features, call an API, or
fit a model. Gains must already be validated and neutralized for excluded slots.
"""
from __future__ import annotations

import random

import numpy as np

from experiments.jev_router.serialization_study import model as v1

PLACEMENTS = ('query_row', 'source_value', 'final_representation')
PRIMARY_PLACEMENT = 'final_representation'
INPUT_ORDER = v1.INPUT_ORDER
RL_INPUT_ORDER = v1.RL_INPUT_ORDER


def source_value_attention_class():
    """Gate projected source values, retaining attention probabilities and bias.

    The original TF2.6 attention implementation still computes QK, softmax,
    dropout and PV. Its V input alone changes to g[k] * V[k]. A low gain at k
    therefore affects all queries retrieving that source, not only query k.
    """
    import tensorflow as tf

    base = v1.gain_attention_class()  # Includes the frozen TF2.6 runtime guard.

    class SourceValueAttention(base):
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
            projected_value *= tf.cast(gain, projected_value.dtype)[:, :, None, None]
            context, probabilities = self._compute_attention(
                projected_query, projected_key, projected_value, attention_mask, training)
            output = self._output_dense(context)
            return (output, probabilities) if return_attention_scores else output

    # Match audited Keras weight paths for initialization and parity checks.
    SourceValueAttention.__name__ = 'MultiHeadAttention'
    return SourceValueAttention


def _final_representation_definition():
    source = v1._adapted_definition()
    second = 'features = TransformerBlock(4, 1, 4)(features, gain=gains[:, :, modality_index])'
    append = '        encoded.append(features)'
    if source.count(second) != 1 or source.count(append) != 1:
        raise ValueError('Audited final-representation attachment point changed')
    source = source.replace(second, 'features = TransformerBlock(4, 1, 4)(features)', 1)
    return source.replace(append,
        '        features = layers.Multiply(name="final_gain_" + modality[modality_index])('
        '[features, gains[:, :, modality_index:modality_index + 1]])\n' + append, 1)


def build_model(placement, seed, gate='supplied', descriptor_dim=768,
                learning_rate=0.0002, dropout=0.5):
    """Return a compiled, untrained model with a supplied or learned AVT gain.

    query_row reproduces v1 RJ_DESC. source_value and final_representation are
    new architecture conditions; their clinical performance is not established.
    Final-representation gains act after both unimodal LayerNorm/FFN blocks and
    immediately before concatenation/GAP. No additional normalization is added.
    Supplied inputs are [A,V,T,positions,gains]; learned inputs substitute
    [descriptor,eligibility] for gains and reuse v1's masked two-layer gate.
    """
    import tensorflow as tf

    if placement not in PLACEMENTS:
        raise ValueError('Unknown gain placement: ' + str(placement))
    if gate not in ('supplied', 'learned'):
        raise ValueError('Unknown gate source: ' + str(gate))
    if not isinstance(descriptor_dim, int) or descriptor_dim < 1:
        raise ValueError('descriptor_dim must be a positive integer')
    condition = 'RL_DESC' if gate == 'learned' else 'RJ_DESC'
    if placement == 'query_row':
        model = v1.build_model(condition, seed, descriptor_dim=descriptor_dim,
                               learning_rate=learning_rate, dropout=dropout)
    else:
        _, common = v1._initial_weights(int(seed), learning_rate, dropout)
        source = (_final_representation_definition() if placement == 'final_representation'
                  else v1._adapted_definition())
        attention = (v1.gain_attention_class() if placement == 'final_representation'
                     else source_value_attention_class())
        scope = {'np': np, '_GainMultiHeadAttention': attention,
                 '_router_inputs': v1._router_inputs, '_condition': condition,
                 '_descriptor_dim': descriptor_dim}
        v1._compile_definition(source, scope, 'v2_' + placement)
        model = scope['build_model'](seed, modality='AVT', cross_modal=False,
                                    learning_rate=learning_rate, dropout=dropout)
        v1.set_shared_weights(model, common)
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        model._jev_condition = condition
        model._jev_source_sha256 = v1.V9_CODE_SHA256
    model._jev_placement = placement
    model._jev_gate_source = gate
    return model


def placement_report(model):
    report = v1.parameter_report(model)
    report.update(placement=model._jev_placement, cross_modal=False,
                  gate_source=model._jev_gate_source,
                  primary=model._jev_placement == PRIMARY_PLACEMENT,
                  gain_location={
                      'query_row': 'second unimodal attention: softmax row * gain[q]',
                      'source_value': 'second unimodal attention: projected value[k] * gain[k]',
                      'final_representation': 'final unimodal representation[q] * gain[q], before concat/GAP',
                  }[model._jev_placement])
    return report
