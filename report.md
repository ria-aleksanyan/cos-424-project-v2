# Can leftover words still name the verb?

After the verb is removed from a sentence, do the remaining words still name that action? A labeler trained only on Ego4D home narrations is frozen and then scored on AgiBot robot commands. The question is whether the leftover text carries the verb, and which reading of that text carries it from a kitchen narration to a robot command.

The figures are in `analysis.ipynb`. This report uses the numbers saved there.

## Motivation

Household tasks such as pouring, opening, and moving objects are described in two different ways. Ego4D Forecasting Hands and Objects stores a verb apart from the spoken sentence. AgiBot World stores a written command on each robot action, and that command has no Ego4D verb until one is assigned. If a program can name the verb from the words left behind, the label is in the leftover text and not only in the verb token itself. If it cannot, the two kinds of language do not share a usable description of the action once the verb is gone.

## What changed after Milestone 2

The three questions in the proposal are unchanged. On Ego4D validation narrations the labeler never trained on, how often do the leftover words name the right verb? How far does that score drop on an AgiBot command? Which reading carries more of the score, a word count or a sentence embedding?

The repository has no written feedback from the course staff. The analysis follows the proposal, with these changes.

The label set is the 37 verbs whose Ego4D taxonomy head is also an AgiBot skill name. The proposal already named that list. Videos that appear in both the training file and the validation file are removed from both splits before any count or model. The proposal scored participant overlap and did not remove those videos. The robot test is the 19,063 commands where both readers chose the same verb, not a small hand-labeled sample. A rule and two perceptrons sit beside the word-count and embedding logistic regressions. Settings are chosen by cross-validation on the Ego4D training rows only, then frozen.

## Data

Ego4D is the Forecasting Hands and Objects release. Each action is joined to the narration whose timestamp falls inside the action window and is closest to the middle of that window. A second sentence within 0.75 seconds is marked ambiguous and left out of the score. A leading camera-wearer tag is removed. The labeled verb is deleted, including the synonyms inside a label such as `take_(pick,_grab,_get)` and the irregular and regular forms of that verb.

The narration file has 2,515,187 sentences. The train and validation action files together have 97,001 rows. Two hundred nineteen videos sit in both files and are removed, leaving 659 training videos and 263 validation videos. The join that remains has 44,392 rows. Of those, 17,604 are ambiguous. The 26,788 scoring rows cover 922 videos, 189 participants, and 112 Ego4D verbs. The median leftover is 4 words on the scoring rows and 5 words on all joined rows.

The models see only the 37 shared verbs. That cut leaves 7,790 training rows, covering all 37 verbs, and 2,821 validation rows, covering 34 of the 37. Eight training leftovers are empty. No validation leftover in this cut is empty.

AgiBot commands come from the task-info files. Both readers assign a verb independently. The score uses `agibot-labels/agibot-37-command-verb.csv`: 19,063 commands where the two choices agree. The process file has 19,449 rows and 386 disagreements. Those disagreements are counted and not scored. The skill name on the robot action is not the label. The AgiBot leftover deletes the agreed verb and keeps words such as place and pick.

## Methods

Every weight is fit on the 7,790 leakage-free Ego4D training rows. Validation rows, including the participant-overlap cut, and the agreed AgiBot commands are scored after that freeze.

The rule guesses a shared verb only when exactly one of those verbs is still written in the leftover. Otherwise it guesses the most common of the 37 in the training rows. Put is not in the 37, so that guess is hold. Hold is the floor.

The word-count model is TF-IDF unigrams and bigrams plus logistic regression. The embedding model passes each leftover through frozen `all-MiniLM-L6-v2` and uses a separate logistic regression. The embedding is not fine-tuned. Two perceptrons read the same inputs: one on the TF-IDF vector and one on the MiniLM vector.

Settings are chosen with five-fold stratified macro-F1 on the training rows. Logistic regression tries `C` in {0.01, 0.1, 1, 10} and class weight in {none, balanced}. The perceptron tries one hidden layer of width 64 against two layers of width 64, with L2 penalties 0.01 and 0.1. A verb with fewer than five training rows stays in every training fold. Those verbs are catch (3), wave (2), clap (1), and point (1). The chosen settings are word count at `C` 10 with no class weight, embedding at `C` 10 with no class weight, the word perceptron at `(64,)` and alpha 0.01, and the embedding perceptron at `(64, 64)` and alpha 0.01. Training macro-F1 at those settings is 0.276, 0.254, 0.226, and 0.187.

Macro-F1 uses the labels present in the scored rows. The same-verb comparison below restricts Ego4D validation and AgiBot to the verbs that appear in both, so the drop is not an artifact of the three verbs missing from validation.

## Results

On all 2,821 Ego4D validation rows, the tuned embedding leads. Its macro-F1 is 0.106 and its accuracy is 0.171. The tuned word count is at 0.088 macro-F1 and 0.164 accuracy. Untuned, the two readings are close: word count 0.078, embedding 0.077. The rule is at 0.005 macro-F1 and 0.075 accuracy, which is the hold floor. Neither perceptron beats the tuned linear model of the same reading. The word perceptron is at 0.070 and the embedding perceptron is at 0.073.

Dropping validation rows whose participant also appears in training leaves 627 rows. The tuned word count stays at 0.087. The tuned embedding falls from 0.106 to 0.084. The participant cut does not remove the result. It does take back part of the embedding's lead.

On the 19,063 agreed AgiBot commands the order reverses. The tuned word count holds a macro-F1 of 0.094, against 0.088 on all Ego4D validation rows. The tuned embedding falls to 0.070. Accuracy moves the other way for the word count, from 0.164 at home to 0.174 on the robot commands, and for the embedding from 0.171 to 0.109. The word perceptron reaches 0.316 accuracy and only 0.055 macro-F1, so it is right more often by concentrating on frequent verbs.

The fairer drop uses the verbs shared by the two tests. On that slice the tuned word count goes from 0.108 to 0.094, a drop of 0.014. The tuned embedding goes from 0.110 to 0.070, a drop of 0.040. The untuned word count drops further, by 0.067, because its home same-verb macro-F1 is 0.109 and its AgiBot macro-F1 is 0.042. Tuning is what lets the word count travel.

The misses have a shape. On AgiBot, the rule calls hold on 8,506 move commands. Tuned word-count move commands that still say place are usually called pour: 4,567 pour, 2,184 move, 474 turn, and 406 open. Place stays in the leftover because place is not the labeled verb. Lift is often called move. Commands whose home verb had a high word-count F1 are right more often than commands whose home verb had a low F1. The perceptrons do not recover the verbs the linear models miss.

Training cross-validation sits far above the validation score. The chosen word count is 0.276 in training folds and 0.088 on validation. The curve over `C` is still rising at 10. That gap is a limit of this grid, not a second test set.

## Limitations

The narration file is licensed and is not in the project folder, so a fresh run of the notebook stops when it looks for that file. The saved notebook still shows the join, the figures, and the tables from the run that had the file.

Three of the 37 verbs never appear in the validation rows, so a macro-F1 on all validation rows is not the same average as a macro-F1 on the AgiBot commands. The same-verb drop is the comparison that answers the second question.

Ambiguous joins, 17,604 of them, are excluded. If those windows are the harder sentences, the scored rows are the easier ones. The strip can leave a different verb in the sentence. The hold example still says "picks." AgiBot commands were labeled by the two readers, and 386 disagreements were left out. The robot score depends on that agreement. The style of a home narration and a robot command remains different after the verb is removed. The embedding was not fine-tuned, and the logistic grid stops at `C` 10 while the training curve is still rising.

## Conclusion

A few of the 37 verbs are recovered from the leftover at home, and most are not. On Ego4D validation the tuned embedding is ahead of the tuned word count, 0.106 against 0.088. On the agreed robot commands the word count is the reading that still matches its home score. Its same-verb macro-F1 drops by 0.014, from 0.108 to 0.094. The embedding's same-verb macro-F1 drops by 0.040, from 0.110 to 0.070. Most robot commands are still missed. The leftover carries a weak name for the verb, and a count of the remaining words carries more of that name onto a robot command than a frozen sentence embedding does.
