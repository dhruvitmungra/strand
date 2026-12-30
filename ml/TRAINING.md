# Training on free resources

Nothing trains on a laptop or phone. Checked in December 2026; free offers change often.

| Service | Role | What it gives | Watch out for |
|---|---|---|---|
| [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage) | Main | 30 GPU hours a week, sometimes more; 16 GB cards; sessions up to 12 hours | Needs phone verification |
| [Google Colab free](https://colab.research.google.com/) | First backup | Sessions up to 12 hours | No published quota; can stop when idle |
| [Lightning AI free](https://lightning.ai/) | Second backup | One studio with storage that persists | Restarts every 4 hours; monthly credit unconfirmed |
| [Modal Starter](https://modal.com/resources/best-free-cloud-gpu-tiers) | Only if no card is needed | $30 of credit a month | Use beyond the credit is billed |

Ruled out: SageMaker Studio Lab (closed to new users), Paperspace free (8 GB card), Hugging Face
ZeroGPU (minutes a day, meant for demos).

**Rules**

1. No payment details are entered on any service.
2. Every run saves a checkpoint at least every 30 minutes and can resume elsewhere.
3. Datasets and checkpoints live in one private store that every service can read.

## Phase 1: judging the teacher

[`teacher/phase1.ipynb`](teacher/phase1.ipynb) makes about 200 before/after pairs with FLUX.2 klein 4B
and packs them into one page for judging by eye. No training starts until most of them look real.

- **People:** 27 openly licensed photos and 73 invented portraits, balanced across six skin tones.
- **Edits:** a buzz cut and short stubble for each person.
- **Automatic checks:** how far the face moved, and how much the face, background and styled area
  changed. The ratings show which limits separate good pairs from bad ones, so later runs can reject
  failures without a person looking.
- **Photo rules:** no children, no public figures, no names or identity labels. The repository holds
  only photo IDs and credits. Notebook output stays private because it includes edited real people.

**Result, 30 December 2026: passed.** One person rated 55 of the 200 pairs, in random order, knowing
the second picture was edited.

| | Look real | Likely true rate (95% range) |
|---|---|---|
| All | 54 of 55 | 90% to 100% |
| Buzz cut | 22 of 23 | 79% to 99% |
| Short stubble | 32 of 32 | 89% to 100% |
| Real photos only | 14 of 14 | 78% to 100% |

- **The one failure was not a one-off.** A later look at 42 buzz cuts found long hair left behind for
  every man whose hair reached his shoulders (10 of 10), and for nobody else (0 of 32). The rated
  sample held only one of them. Phase 2 uses different wording for long hair and checks for it.
- **Face movement was mostly noise.** The first check put it above 8% of the distance between the eyes
  in 4 of the 55. Measured with the app's face model, the 42 buzz cuts moved by at most 1.4% of the
  face height.
- **Speed:** about 560 edits an hour on two T4 cards. Each picture took 6.9 seconds in float16, against
  42.9 in bfloat16.
- **Prompt lesson:** the first run listed glasses among the things to keep, and the model put glasses
  on men who had none. Glasses are now named only for people wearing them, and the second run's preview
  shows none added.

The notebook installs its own pinned environment. CI runs the whole notebook with a miniature model;
it does not cover GPU memory, speed or picture quality.

## Phase 2, step 1: the buzz cut training set

[`teacher/buzz_dataset.ipynb`](teacher/buzz_dataset.ipynb) makes about 5,000 before/after pairs. It needs
about 16 GPU hours, split into two Kaggle runs; the second continues from the first.

1. **Invent a man.** Each description mixes skin tone, home region, age, face features, hair, beard,
   place, light, camera and angle. Skin tones take turns, so each gets the same share. One description
   makes four people with different faces.
2. **Give him a buzz cut.** Men with long hair get "Cut off all of this man's long hair…", because the
   usual wording leaves it hanging at the back. In a test on eight hard cases it worked every time.
3. **Check it** with the app's own face and hair models. If long hair is left, try again with other words.
4. **Save it** with both hair masks, 478 face points and the head pose, so training needs no more
   measuring. Rejected pairs are saved too, marked with the reason, so limits can be changed later.

| Check | Rejects a pair when |
|---|---|
| Leftover hair | Hair still hangs beside the lower face, or places that held long hair look unchanged |
| Not cut | Most of the hair on top looks unchanged |
| Face moved | Face points moved by more than 3% of the face height |
| Face changed | The middle of the face changed by more than 30 of 255 |

The leftover-hair limit is 0.03. On 72 pairs checked by eye, loose leftover hair scored 0.047 or more
and clean haircuts 0.02 or less. 24 of those pairs are kept as automated tests.

**The check cannot see buns, ponytails, tied hair or braids**, so nobody in the set has them. Little is
lost: training hides the old hair, so only the shape of its area matters.

**For the training step:** edits sometimes trim a beard. Take the visible face from the *after* picture,
so the network is never asked to paint a beard that the input contradicts.

**Rehearsed on 30 December 2026** with the real model at full size, on free GitHub machines without a GPU,
and checked by eye:

| Men | Accepted | Clean, of those accepted |
|---|---|---|
| Short or medium hair | 18 of 18 | 18 |
| Loose long hair, final wording | 25 of 30 | 24 (one had a stray tuft in the background) |

All five rejected men looked fine, so the check throws away some good pairs with dark backgrounds. That
costs about 3% of the set. Speed and memory on Kaggle's cards are carried over from phase 1, not
measured again.

**Splits:** 96% training and 4% held back, by description, so near-twins never sit on both sides. The
27 real photos from phase 1 are for testing only and are never trained on.

**Known gap:** every training face is invented. Real cameras add blur, noise and odd light, so training
must add those, and the real photos and the phone test show whether it worked.
