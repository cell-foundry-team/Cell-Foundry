# Minutes - Biweekly Meeting with Mentor

**Date:** 3 December 2026 

**Time:**  16:00 - 17:00

**Attendees:** 
- Mentor - Prof. Dr. Magda Gregorová

- Team - Pavin Sumathi Palanichamy, Prethebha Muthukumaran, Priyam Jha.


---

## Project status and update

The team presented the current progress of CellFoundry, the collaboration with IMES (Institut für Medizintechnik Schweinfurt, THWS). The meeting covered feedback from the poster presentation, the updated active learning pipeline, further model experiments, and the recreation of the Cellpose training pipeline. The mentor was satisfied with the progress on porcine bright-field images and encouraged the team to focus on improvements that provide practical value to IMES, rather than spending too much time optimizing an already promising solution. **Fat proportion remains the primary objective, with human-cell segmentation as a valuable additional contribution.**

## Feedback from the poster presentation

- The overall feedback was positive. The team demonstrated a good understanding of the project and communicated its objectives, progress and expected deliverables clearly.
- The limited amount of annotated data and the difficulty of obtaining additional annotations from IMES were discussed during the poster presentation.
- The mentor advised the team to split up when several visitors approach the poster, so that each member can explain the project independently to a different group.
- The team received additional technical suggestions from PhD students, including alternative learning strategies and the question of whether IMES values accuracy or inference speed more.

## Active learning and data versioning

The team followed up on the previous active learning approach using the three selected models: **CP-Dino ViT-B, CP-Dino ViT-L and CP-SAM**. The initial annotation review package had been sent to IMES, and the team was waiting for the reviewed annotations, expected by the end of the week.

The team has established a data-tracking mechanism with date-wise folders, dataset fingerprints, Git versions and logs of the annotation packages. A script has also been prepared to store returned annotations according to the date of the original request, the annotator and the feedback received, so that data versions and corrections can be traced.

### Active Learning 2.0

The updated pipeline uses the fine-tuned versions of the three models instead of their zero-shot versions. The models were applied to the 105 additional unannotated porcine bright-field images.

| Metric | Result |
|---|---|
| Unannotated images processed | 105 |
| Total detected cells | 22,562 |
| Cells agreed upon by all three models | 18,405 |
| Three-model agreement | Approximately 81.6% |

The predictions are grouped according to the number of models that identify a cell:
- **Gold/Yellow:** all three models agree.
- **Orange:** two models agree.
- **Red:** only one model identifies the cell.

The mentor asked the team to define precisely how agreement is calculated, since the predicted cell boundaries will not be identical. The exact overlap metric, matching threshold and calculation of the agreement percentage must be documented. IoU and different thresholds were mentioned, but the exact setting was not established clearly during the discussion. Agreement between models indicates confidence, not independently verified accuracy.

## Annotation review strategy

The team proposed sending approximately 100 cropped cell thumbnails to IMES for the next review, with an estimated annotation time of 30 to 45 minutes. The package would mainly contain orange and red predictions, with a small selection of gold predictions mixed in.

- **Blind verification.** The mentor supported including some gold predictions without telling the annotators which models agreed. This provides a way to check whether the high-consensus predictions are also accepted by human experts.
- **Uncertain predictions.** The orange and red predictions should receive more attention, as correcting them may provide information that the models have not already learned.
- **Sample selection.** The team should consider whether to select uncertain predictions randomly or inspect and filter them first. The mentor did not prescribe one approach; the final selection strategy remains open.
- **Annotation feedback.** The biologists should be able to accept, reject or correct the draft masks. The team will decide whether to increase the size of future review packages based on the time and feedback received.

## Retraining with additional annotations

The team discussed using the gold predictions as pseudo-labels to retrain the existing models. The mentor noted that the benefit may be limited because the three models already agree on these cells. Nevertheless, additional positive examples may help where the models underestimate the fat area. The effect should be measured rather than assumed.

The gold annotations could also be used to train another model, or the other models could act as teachers to improve the most efficient of the three selected models. The mentor asked the team to preserve the existing six-image test set so that performance before and after retraining can be compared on the same independent data.

### Learning from rejected predictions

A central question was how to use expert-confirmed false positives in training. The current annotation process mainly supplies examples of what is a fat cell. The mentor asked how the team would explicitly tell a model that a predicted cell is not a fat cell, so that the same mistake is not repeated.

- The team proposed maintaining separate records of rejected predictions (hard negatives), corrected masks and accepted annotations.
- The mentor asked the team to investigate how rejected predictions can be represented in the training data and incorporated into the loss function, so that the negative feedback contributes to gradient-based optimization.
- Simply collecting rejected predictions is not enough unless the training pipeline can use that information.
- The answer to this question should also guide which predictions are selected for expert review.

No specific loss function or hard-negative training mechanism was agreed on during the meeting.

## Additional model experiments and error analysis

The team presented the results of further model experiments, including four-fold evaluation, pseudo-labeling and nnU-Net.

| Experiment | Observation |
|---|---|
| Four-fold evaluation | Average reported error of approximately 2.3 pp (percentage points) |
| Pseudo-labeling with two models | Training a new CP-SAM using the generated labels did not give a significant improvement |
| nnU-Net | Performance was below that of the three selected models; extended training brought little improvement |
| Error analysis | Five images showed errors greater than 4 pp |

In one example, the expert annotation covered 22.9% of the image and the model predicted 17%, giving an absolute error of 5.9 pp. The images with larger errors had relatively high cell counts, and the models tended to underestimate the fat area. The cause of the underestimation has not yet been established.

The mentor noted that semantic segmentation may be sufficient for the current goal of measuring fat proportion, as distinguishing individual touching cells is mainly relevant to cell counting. nnU-Net may therefore still be explored, including training on additional annotations, but the mentor did not expect it to outperform the three existing models without substantial improvement.

## Learning approaches suggested during the poster presentation

- **Mixed supervised and unsupervised learning.** The mentor was skeptical about the additional benefit because the current models already use pretrained feature extractors and have been fine-tuned. Learning another representation may not provide much improvement in this setting.
- **Self-adaptation.** The proposed teacher-student approach uses different strengths of augmentation for the teacher and student. It has been researched but not yet tested by the team. The expected benefit was considered limited.
- **LoRA fine-tuning.** This may reduce the cost of fine-tuning, but the mentor did not consider it a major priority given the existing results and relatively short training times.
- **Other model candidates.** One suggested model has a non-commercial licence. It may be worth testing for research, but the actual licence and compatibility with the intended IMES use must be checked before including it in the final delivery.

## Recreation of the Cellpose training pipeline

The team reported that the existing Cellpose training functions did not provide the desired control over cropping, sampling and augmentation. A custom recreation of the original training pipeline, called **Stage 0**, has been implemented without intentional changes to the underlying method, so that individual components can be modified and their effects measured.

The original and recreated pipelines were compared using three different random seeds. The team also investigated image-channel handling, the Vision Transformer backbone and the Cellpose flow-based mask generation mechanism.

The mentor clarified the distinction between the preprocessing, the pluggable neural-network backbone and the post-processing that produces cell masks. The discussion covered the following:
- The Vision Transformer treats image patches as tokens and applies attention across them.
- Cellpose predicts pixel-level flows and cell-probability information; the flows are used to separate individual cells, including touching cells.
- The team should understand which parameters affect which stage of the pipeline before modifying them.
- Detailed study of the backbone architecture should not take priority over experiments that directly improve fat-area estimation.
- Better separation of touching cells does not necessarily improve the primary metric if the total predicted fat area is unchanged.

## Augmentation and prediction settings

The team initially proposed beginning with prediction-stage settings, since these can be tested without retraining. The settings discussed included cell-probability and flow thresholds, tile overlap and test-time flipping.

The mentor recommended changing the order of the experiments and **prioritizing data augmentation, cropping and sampling**. These can increase the effective amount of training data, and fine-tuning the efficient CP-Dino model was reported to take only about 13 minutes. The team can run training experiments while investigating the more complicated prediction parameters.

- Explore suitable augmentations and cropping strategies first.
- Investigate sampling strategies, including whether images with many cells or larger errors should be sampled more frequently.
- Evaluate prediction and post-processing settings after the initial augmentation experiments. Understand how each parameter affects the output rather than relying solely on suggested settings.
- Check whether changing the cell-probability threshold reduces underestimation without introducing excessive false positives.

## Experimental protocol and reproducibility

The mentor advised the team to simplify its experimental protocol to avoid unnecessarily multiplying the number of runs.

1. Use one fixed random seed during the initial search for useful configurations.
2. Once a promising configuration is found, repeat it using three seeds to check whether the improvement is robust and not merely due to the seed.
3. Fix GPU-related seeds where practical to make experiments easier to reproduce.
4. Use the validation set for development and parameter selection. Keep the six-image test set untouched until final evaluation of selected configurations.
5. Do not repeat full cross-validation for every exploratory configuration.
6. Track settings, model weights and experimental results systematically.

The team intends to carry out initial experiments on the most efficient model before transferring useful changes to the other models.

## Final model and integration with IMES

Three possible approaches to final delivery were discussed:

| Approach | Description |
|---|---|
| Single model | Deliver the best suitable individual fine-tuned model |
| Unified ensemble (informally called BEAST) | Run all three models internally and combine the predictions through a single interface |
| Efficient target model | Use the other models as teachers to improve the fastest model |

The mentor suggested that a unified ensemble could be useful because IMES would receive one interface rather than having to run and combine three separate models. The ensemble should retain the gold, orange and red agreement categories, allowing users to identify predictions that require further review. This could reduce the amount of manual annotation needed.

The team must check the licences of the selected models and ensure that the delivered pipeline is open source, compatible with the IMES application and supports BFloat16 precision. Inference time and GPU requirements should also be considered. The mentor expects that accuracy may matter more than speed because the users work with static images, but this preference should be confirmed with IMES. No final delivery architecture was selected.

A physical meeting with IMES in January was suggested to present the current results and agree on the priorities for the remaining project period.

## Human-cell segmentation

The mentor strongly encouraged the team to explore the human bright-field images. The team has already made good progress on porcine images, so testing whether the existing solution generalizes to human cells may offer more value than extensive additional optimization on porcine data.

- Run the existing fine-tuned models on human images to establish an initial baseline.
- Reuse the current evaluation and model-agreement pipeline where possible.
- Compare against the IMES model on human images if a meaningful comparison is possible; its performance on human data has not been established.
- Investigate the effect of higher cell density and overlapping or diffuse cell boundaries.
- Consider transferring useful augmentation and prediction settings to the human-cell pipeline later.

The mentor clarified that the team does not need to repeat the complete optimization exercise on human data at this stage. The initial goal is to find out what the existing models can achieve. **Porcine fat-area estimation remains the main deliverable.**

## Research paper

The mentor recommended starting the four-page research paper now, using the provided template. The team should first prepare an outline with bullet points describing what each section will communicate, rather than immediately writing the full paragraphs.

- **Main contribution.** Decide on the most important message of the paper and allocate the limited space accordingly.
- **Related work and methodology.** Keep these concise because the project uses existing model architectures rather than introducing a new architecture.
- **Results and ablation studies (main emphasis).** Explain which models were evaluated, why the three selected models were retained, which changes produced improvements and which experiments did not help.
- Use suitable tables and figures to show the progression from the initial models to the final solution and identify the factors that contributed most to the performance gains.

The mentor may organize a general paper-writing session in January.

## Risks and hurdles

- The return of expert-reviewed annotations depends on IMES.
- The exact model-agreement calculation and review sampling strategy still need to be established.
- A method for learning from rejected predictions has not yet been identified.
- Partial annotations and underestimation on densely populated images remain concerns.
- The benefit of retraining on high-consensus pseudo-labels has not yet been established.
- Human-cell performance is not yet known.
- The final delivery architecture, licence compatibility and IMES's speed-versus-accuracy preference remain open.

## Priorities until the next meeting

1. Follow up on the annotation package sent to IMES and maintain the data-versioning records when feedback arrives.
2. Document the exact definition of model agreement, including the overlap metric and threshold.
3. Prepare the next review package of approximately 100 thumbnails, mainly orange and red predictions, with selected gold predictions for blind verification.
4. Investigate how expert-rejected predictions and hard negatives can be incorporated into model training and the loss function.
5. Run initial human-cell experiments using the existing fine-tuned models and establish a baseline.
6. Prioritize augmentation, cropping and sampling experiments using the efficient model, with the validation set for configuration selection.
7. Investigate the underestimation of fat area in images containing many cells and assess whether additional annotations help.
8. Prepare the research paper outline, focusing on results, ablation studies and the contribution of individual improvements.
9. Continue assessing the final model delivery options and prepare to clarify the remaining requirements with IMES in January.

## Next meeting

The next meeting was agreed for **Wednesday, 16 December 2026, at 09:00 CET** (in person). The mentor indicated that the calendar would be updated.
