# Data access, participant splits, and inputs

Everything on this page summarizes the Experimental Setup section of the manuscript. This repository contains no interview data, no features, no labels, and no Jev outputs.

## Dataset

- **Corpus:** DAIC-WOZ, which provides recorded interviews, response transcripts, and nonverbal measurements for depression research.
- **Access:** DAIC-WOZ is not redistributed here. Request it from its official distributor and follow its data use terms. The manuscript cites the corpus papers and the official documentation as its sources.
- **Label:** the supplied participant-level binary PHQ-8 screening label. There is one label per participant, not one per response. These are screening labels, not clinical diagnoses.

## Participant splits

The official training, development, and test splits are used. Counts after exclusions, as reported in the manuscript:

| Split | Participants | Positive labels |
|---|---|---|
| Training | 107 | 30 |
| Development | 32 | 11 |
| Test | 46 | 14 |

Exclusions reported in the manuscript:

- one unreadable development archive;
- transcripts without interviewer turns from two development participants and one test participant.

This repository does not list participant identifiers.

## Slots and response selection

- Each interview is mapped to 85 fixed question slots that correspond to a common list of interview questions. Not every participant answers every question.
- Repeated questions retain the last response with valid text and timestamps.
- Follow-up questions keep their slots but use the position ID of the root primary question, or their own ID when the root is unavailable.
- Slots without a selected response have zero feature inputs.

## Numerical inputs to the predictor

| Modality | Feature | Dimension |
|---|---|---|
| Text | Frozen RoBERTa first-token embedding from up to 510 content tokens | 768 |
| Audio | eGeMAPSv02 functionals from concatenated response audio | 88 |
| Visual | Means and population variances of 68 two-dimensional landmarks, first valid frame per interview second | 272 |

## Eligibility for Jev assessment

A response is eligible when it has a question, all three modalities, and an observation record within 4,096 RoBERTa-tokenizer content tokens. The response text in the record uses at most its first 510 content tokens. Ineligible responses keep unit multipliers; participants are not removed.

## Training-set augmentation

- Two additional copies per positive training participant give 167 training inputs (107 + 2 x 30).
- Each copy jointly zeros 10 of the 85 slots, selected at random without replacement and including empty slots, while preserving position IDs.
- Masked slots use unit multipliers, and zero gate-description vectors and eligibility.
- Development and test are not augmented.

## What you need to redo the experiments

The study implementation is in [experiments](../experiments/). A participant-level rerun requires approved DAIC-WOZ access, prepared features, compatible Jev outputs or authorized service access, and the historical software environment. The frozen-model evaluation also requires the original checkpoints.

Request access through the [USC DAIC-WOZ project](https://dcapswoz.ict.usc.edu/).
