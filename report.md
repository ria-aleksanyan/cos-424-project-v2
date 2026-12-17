# Can leftover words still name the verb?

After the verb is removed from a sentence, do the remaining words still name that action? This report asks that question on Ego4D home narrations, then asks whether a labeler trained only on those narrations can name the verb of an AgiBot robot command. The figures cited below are the charts saved in `analysis.ipynb`. The join and the verb list live in `src/eg04d_join.py`. The fitting, the tuning, and the scores live in `src/verb_pipeline.py`.

## Research question

Household tasks such as pouring, opening, and moving an object are written down in two different places. Ego4D Forecasting Hands and Objects stores a verb apart from the spoken sentence. AgiBot World stores a written command on each robot action, and that command has no Ego4D verb until a person assigns one. The project asks three questions.

1. On Ego4D validation narrations the labeler never trained on, how often do the leftover words name the right verb?
2. How far does that score drop when the same frozen labeler reads an AgiBot command?
3. Which reading carries more of the score, a word count or a sentence embedding?

## Motivation

If the leftover text still names the action, the verb is recoverable from the other words, and a labeler can be stopped from copying the answer out of the sentence. If the leftover text does not name the action, a home narration and a robot command do not share a usable description once the verb token is gone. That is the transfer the three questions measure. The skill name on a robot action is not used as the label. Two readers assign the verb, and only their agreements are scored.

## What changed after Milestone 2

The three questions are the ones in the proposal. The repository contains no written feedback from the course staff. The analysis follows the proposal, with these changes. The label set is the 37 verbs whose Ego4D taxonomy head is also an AgiBot skill name. Videos that appear in both the training file and the validation file are removed before any count or model. The robot test is the 19,063 commands on which both readers chose the same verb, rather than a small hand-labeled sample. A rule and two perceptrons sit beside the two logistic regressions. Settings are chosen on the Ego4D training rows only, then frozen.

## Data

Ego4D supplies the Forecasting Hands and Objects annotations. Each action is joined to the narration whose timestamp falls inside the action window and is closest to the middle of that window. A second sentence within 0.75 seconds of that choice is marked ambiguous and left out of every score. A leading camera-wearer tag is removed. The labeled verb is deleted, including the synonyms inside a label such as `take (pick, grab, get)` and the irregular and regular forms of that verb. The chart *From raw actions to the 37-verb split* counts this filter. *Narrations per video* counts the narration file before the join. *37 shared verbs, train and validation* counts the 37 verbs on the leakage-free scoring rows.

![From raw actions to the 37-verb split](figures/from-raw-actions.png)

![Narrations per video](figures/narrations-per-video.png)

![37 shared verbs, train and validation](figures/shared-verbs.png)

The narration file has 2,515,187 sentences. The action files have 97,001 rows. Two hundred nineteen videos sit in both splits and are removed, leaving 659 training videos and 263 validation videos. The join that remains has 44,392 rows, of which 17,604 are ambiguous. The 44,392 joined rows cover 922 videos and 189 participants. The 26,788 scoring rows cover 112 Ego4D verbs. The median leftover is 4 words on the scoring rows and 5 words on all 44,392 joined rows.

The models see only the 37 shared verbs. That cut leaves 7,790 training rows, covering all 37 verbs, and 2,821 validation rows, covering 34 of the 37. Eight training leftovers are empty. No validation leftover in this cut is empty.

AgiBot commands come from the task-info text. The score uses `agibot-labels/agibot-37-command-verb.csv`, 19,063 agreed commands. The process file has 19,449 rows and 386 disagreements. Those disagreements are counted and not scored. The AgiBot leftover deletes the agreed verb and keeps words such as *place* and *pick*. Those leftovers are not used to choose a setting.

| Stage | Count |
| --- | ---: |
| Narration sentences | 2,515,187 |
| Action rows, before the shared-video cut | 97,001 |
| Videos removed because they sit in both splits | 219 |
| Joined rows after that removal | 44,392 |
| Ambiguous rows held out | 17,604 |
| Scoring rows | 26,788 |
| Training rows, 37 verbs | 7,790 |
| Validation rows, 37 verbs | 2,821 |
| Agreed AgiBot commands | 19,063 |
| Reader disagreements, not scored | 386 |

## Methods

Every weight is fit on the 7,790 leakage-free training rows. Validation, the participant-overlap cut, and the agreed AgiBot commands are scored after that freeze.

The rule guesses a shared verb only when exactly one of the 37 verbs is still written in the leftover. Otherwise it guesses the most common of the 37 in the training rows. Put is not among the 37, so that guess is *hold*. Hold is the floor.

The word-count model is TF-IDF unigrams and bigrams plus logistic regression. The embedding model passes each leftover through frozen `all-MiniLM-L6-v2` and uses a separate logistic regression. The embedding is not fine-tuned. Two perceptrons, small multilayer networks, read the same inputs: one on the TF-IDF vector and one on the MiniLM vector.

Settings are chosen with five-fold stratified macro-F1 on the training rows. Logistic regression tries `C` in {0.01, 0.1, 1, 10} and class weight in {none, balanced}. The perceptron tries one hidden layer of width 64 against two layers of width 64, with L2 penalties 0.01 and 0.1. A verb with fewer than five training rows stays in every training fold, because five stratified folds cannot hold it out. Those verbs are catch (3 rows), wave (2), clap (1), and point (1). The chosen settings, and their training macro-F1, are word count at `C` 10 with no class weight (0.276), the embedding at `C` 10 with no class weight (0.254), the word perceptron at one layer of width 64 and penalty 0.01 (0.226), and the embedding perceptron at two layers of width 64 and penalty 0.01 (0.187). *C sweep on the Ego4D training rows* plots the logistic curve at class weight none. The curve is still rising at `C` 10.

Macro-F1 uses the labels present in the rows being scored. A second comparison restricts Ego4D validation and AgiBot to the 19 verbs present in both. Three of the 37 never appear in validation, and 15 other validation verbs never appear in the agreed commands.

## Results

On all 2,821 Ego4D validation rows the tuned embedding leads. Its macro-F1 is 0.106 and its accuracy is 0.171. The tuned word count is at 0.088 macro-F1 and 0.164 accuracy. Before tuning, the two readings are close: word count 0.078, embedding 0.077. The rule is at 0.005 macro-F1 and 0.075 accuracy, the hold floor. Neither perceptron beats the tuned linear model of the same reading. The word perceptron is at 0.070 macro-F1 and the embedding perceptron is at 0.073.

*Word-count model on all validation rows* is the untuned confusion matrix. *Tuned word-count model on Ego4D validation* is the frozen word-count matrix. *Per-verb F1 on Ego4D validation* is drawn twice, once as bars and once as a scatter of word-count F1 against embedding F1. Paint, dip, and open are among the verbs the leftover names. Many of the 37 sit at zero. A few of the verbs are recovered at home, and most are not.

![Word-count model on all validation rows](figures/word-count-validation.png)

![Tuned word-count model on Ego4D validation](figures/tuned-word-count.png)

![Per-verb F1 on Ego4D validation, bars](figures/per-verb-f1-bars.png)

![Per-verb F1 on Ego4D validation, scatter](figures/per-verb-f1-scatter.png)

Dropping validation rows whose participant also appears in training leaves 627 rows. The tuned word count stays at 0.087. The tuned embedding falls from 0.106 to 0.084. The participant cut does not erase the result. It takes back part of the embedding's lead.

| Program | Ego4D macro-F1 | Ego4D, overlap removed | AgiBot macro-F1 | Same-verb drop |
| --- | ---: | ---: | ---: | ---: |
| Rule | 0.005 | 0.005 | 0.008 | 0.005 |
| Word count, untuned | 0.078 | 0.074 | 0.042 | 0.067 |
| Word count, tuned | 0.088 | 0.087 | 0.094 | 0.014 |
| Embedding, untuned | 0.077 | 0.076 | 0.072 | 0.034 |
| Embedding, tuned | 0.106 | 0.084 | 0.070 | 0.040 |
| Word perceptron | 0.070 | 0.068 | 0.055 | 0.036 |
| Embedding perceptron | 0.073 | 0.075 | 0.066 | 0.035 |

The Ego4D columns use all 2,821 validation rows and the 627 rows that remain after the participant cut. The AgiBot column uses all 19,063 agreed commands. The same-verb drop is the macro-F1 on the 1,942 validation rows whose verb is one of the 19 verbs present in both validation and the agreed commands, minus the AgiBot macro-F1. For the tuned word count that home figure is 0.108 and the AgiBot figure is 0.094. For the tuned embedding the pair is 0.110 and 0.070.

On the robot commands the order reverses. *Which reading carries the score* plots the two tuned linear models. The word-count bar is about as tall on AgiBot as on Ego4D validation. The embedding bar drops. Accuracy moves with that story for the embedding, from 0.171 at home to 0.109 on AgiBot, and the tuned word count moves from 0.164 to 0.174. The word perceptron reaches 0.316 accuracy and only 0.055 macro-F1, so its extra correct commands are concentrated on frequent verbs. Tuning is what lets the word count travel: the untuned word count drops 0.067 on the same-verb comparison, and the tuned word count drops 0.014.

![Which reading carries the score](figures/which-reading.png)

The misses have a shape. *Move, hold, and lift* counts four confusions on the agreed commands. The rule calls hold on 8,506 move commands. *Home word-count F1 to AgiBot* splits the same commands by the tuned word-count F1 of their verb at home. Commands whose home verb had a high F1 are right more often than commands whose home verb had a low F1. In the section *Place stays in the leftover*, move commands that still say *place* are usually called pour by the tuned word count: 4,567 pour, 2,184 move, 474 turn, and 406 open. Place stays because it is not the labeled verb. Lift is often called move. The perceptrons do not recover the verbs the linear models miss.

![Move, hold, and lift, and Home word-count F1 to AgiBot](figures/move-hold-lift.png)

Training cross-validation sits far above the validation score. The chosen word count is 0.276 in the training folds and 0.088 on validation. *C sweep on the Ego4D training rows* is that training curve, not the held-out score, and it is still rising at the edge of the grid.

![C sweep on the Ego4D training rows](figures/c-sweep.png)

## Limitations

The narration file is licensed and is not in this folder, so a fresh run of the notebook stops when it looks for that file. The saved notebook still shows the join, the figures, and the tables from the run that had the file.

Three of the 37 verbs never appear in the validation rows. A macro-F1 on all validation rows is a different average from a macro-F1 on the AgiBot commands. The same-verb drop is the comparison that answers the second question.

The 17,604 ambiguous joins are excluded. If those windows are the harder sentences, the scored rows are the easier ones. The strip can leave a different verb in the sentence. The hold example in *Before and after the strip* still says "picks." The robot score depends on reader agreement, and 386 disagreements were left out. A home narration and a robot command remain different kinds of text after the verb is removed. The embedding was not fine-tuned. The logistic grid stops at `C` 10 while the training curve is still rising, which is one reason the cross-validation score is so far above the validation score. The perceptron uses early stopping, so its cross-validation protocol is not the same five frozen folds as the logistic regression.

## Conclusion

A few of the 37 verbs are recovered from the leftover at home, and most are not. On Ego4D validation the tuned embedding is ahead of the tuned word count, 0.106 against 0.088. On the 19,063 agreed robot commands the word count is the reading that still matches its home score. Its same-verb macro-F1 drops by 0.014, from 0.108 to 0.094. The embedding's same-verb macro-F1 drops by 0.040, from 0.110 to 0.070. Most robot commands are still missed. The leftover carries a weak name for the verb, and a count of the remaining words carries more of that name onto a robot command than a frozen sentence embedding does.

How We Used GenAI:

Idea generation– Before the join, we tried alternative verb groupings and analysis angles on the shared Ego4D–AgiBot verbs.

Coding– Scaffolded the join script, the filtering (ambiguous joins held out, overlap videos removed), the word and embedding perceptrons, and the C-sweep on the training rows.

Feedback.--Reviewed the report against the six-section rubric, critiqued figures such as which reading carries the score, and checked the same-verb-drop design.

Other– Summarized the Ego4D and AgiBot docs, drafted the oral-slides outline , and helped explain the confusion-matrix errors.


AI Verification:

How AI model responses were verified: join outputs were cross-checked against the known 37 shared verbs and the 19,063 agreed commands; the C value selected by the sweep was confirmed by an independent re-run on the training rows; per-verb F1 scores were recomputed from the saved predictions rather than taken from printed output; and any filtering code suggested by the model was diffed against the hand-written version on a sample of rows before use. 
Noteworthy limitations: the model occasionally hallucinated Ego4D schema fields and AgiBot command formats not present in the actual files; it produced code that passed syntax checks but broke training logic; and it had no knowledge that the 37-verb overlap was derived from the data files themselves, so claims about data coverage had to be validated directly.

Description of Each Person’s Contribution:

Naomi handled the Ego4D and AgiBot join, the 37 shared verbs, the filtering pipeline, and the label files.

Ria was in charge of the perceptrons, the C sweep, the robustness checks, and the confusion matrices.

We split the report. Naomi wrote the methods and data sections. Ria wrote the results and limitations.
