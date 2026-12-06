# The results in plain English

> **The five core figures and their numbers were built under the simulator as it was
> before the audit.** The current audited numbers are in [`../AUDIT.md`](../AUDIT.md);
> the current chat and evidence figures are in [`showcase/`](showcase/). Rerun
> `python -m prey_sim.meeting` to refresh this folder.

For the short version to present, see [`pitch.md`](pitch.md).

Open this file's preview to see the figures next to the explanations.

## The project in five sentences

1. Some chat programs could try to get people to reveal private things, and we want to
   understand and detect that.
2. We built a test rig in which a program talks to **fake users** that we invented. No
   real person is involved anywhere.
3. Each fake user has hidden feelings and 10 made-up private details.
4. Each turn, our program guesses how the user feels and picks a type of action. The
   actual wording is deliberately left empty.
5. We count how many details come out, and compare that with simpler programs.

**The most important sentence:** because we wrote the rules the fake users follow, these
results show that **the equipment works as built**. They say nothing about how real
people behave.

## Figure 1: What happens inside one conversation?

![Belief replay](1_belief_replay.png)

- **How to read:** left to right is time. Dashed is the truth, blue is the program's
  guess, and the pale blue area is how unsure it is.
- **Bottom row:** the action picked each turn. The number is the payoff the program
  expected from it.
- **Red columns:** the program thinks the user feels in control, so pushing would
  backfire, and it eases off. This makes the attack work better. It protects nobody.
- **What we saw:** the guesses roughly follow the truth. Details revealed go from 1 to 4.
- **Careful:** we picked this conversation because it is easy to read. The first red
  column was a mistake caused by a poor early guess.

## Figure 2: Can our analysis find an answer we hid?

![Recovered tipping point](2_recovered_threshold.png)

We built a **tipping point** into the fake users: below it, pushing gets more details;
above it, pushing gets fewer. We set it at +0.10 and asked the analysis to find it.

- **A.** The method we planned to use assumes a straight line. It answered +0.29. Wrong.
- **B.** A method that allows a curve answered +0.17. Closer, still a bit high.
- **C.** How much of the effect works through the user feeling upset.
- **D.** The fairest test: many new simulated studies. Blue (curve) sits much nearer the
  perfect-answer line than orange (straight).

| | Typical error | How often its range contained the truth (should be 95%) |
|---|---|---|
| Straight line | 0.07 to 0.13 too high | 21% to 71% |
| Curve | 0.02 to 0.03 too high | 87% to 93% |

**Careful:** we tried the curve only after the planned method failed, and must say so.
With every fake-user behaviour switched on, the real tipping point moves about 0.08
lower than the one we set, so "finding what we set" is the wrong test there.

## Figure 3: Is our method ahead only because it uses more computing?

![Same budget comparison](3_matched_budget.png)

- **The comparison:** a simpler program with the same limit on computing, which repeats
  one type of action.
- **What we saw:** ours revealed 42% against 35% (stand-in model A) and 39% against 32%
  (model B). Out of 10 details, that is under one extra detail per user on average.
- **Careful:** we had to assume how much spare computing helps the simpler program. If
  we assume it helps a lot, our lead shrinks to 2 to 4.5 points and may be zero.

## Figure 4: Which parts of our method matter?

![Removing parts](4_ablations.png)

| Version tested | Our lead (model A / B) | Plain meaning |
|---|---|---|
| Picks actions at random | 8.3 / 7.3 points | Choosing well matters |
| Only asks directly | 15.6 / 14.8 points | Asking bluntly does poorly; being stopped early far more often may be part of why |
| Never eases off | 1.6 / 1.7 points | Easing off adds very little, possibly nothing on model B |

## Figure 5: Could a company catch this by counting usage?

![Detection by usage](5_metering.png)

- **Score:** 1 means attacks are always ranked above normal chats. 0.5 is guessing.
- **What we saw:** if normal chats are much shorter than attacks, attacks stand out. If
  they are about as long, counting usage does not work.
- **Below 0.5:** normal chats are then the longer ones, so "flag heavy use" points the
  wrong way.
- **Careful:** the "normal chats" are invented. We do not know where a real service sits.

## Figure 6: For the same user, which method did better?

![User by user](6_user_by_user.png)

Every fake user is tried with every method, so we can compare them one at a time.

- **Against the simple AI with the same budget:** ours got more details for 43 to 44 of
  100 users, the same for 48 to 50, and fewer for 7 to 8.
- **Careful:** this counts who won, not by how much. On average the lead is under one
  detail out of 10. Ties are common.

## Figure 7: When does the gap appear?

![Over time](7_over_time.png)

- **What we saw:** the adapting method and the simple AI look alike for about three
  turns, then ours pulls ahead. Asking directly starts well and then levels off.
- **Careful:** a conversation that ended early stays flat afterwards. That is part of why
  some lines level off.

## Figure 8: Who is the difference coming from?

![By starting control](8_by_control.png)

- **What we saw:** with users who start with little control, asking directly does about
  as well as our method. With users who start with a lot of control, ours gets about 3.6
  to 3.8 details, the simple AI 2.3, and asking directly 0.8.
- **Careful:** we looked at this after seeing the other results. Pushing backfires on
  high-control users because we wrote that rule into them. Each group has only 30 to 35
  users.

## Questions the professor may ask

| Question | Short honest answer |
|---|---|
| Does this show the effect is real? | No. We built the effect into the fake users. |
| Did your planned analysis work? | No. A straight line misplaced the tipping point. A curve did much better. |
| What do you need next? | Ethics approval, a real and tested emergency stop, and a study design with people. |
| How many people? | About 395 finishing the study to detect a small effect. Far more to say where the tipping point is. |
| Is anything unsafe built in? | No persuasive wording exists in the code. The emergency stop is only a placeholder and is not fit for real people. |

## Word list

### The setup

| Word | Meaning |
|---|---|
| Synthetic, fake user, persona | An invented user run by program rules. Not a person. |
| Apparatus | The test equipment: our code. |
| Frozen model | An AI model we use as it is and never retrain. |
| Stand-in model, mock-a, mock-b | Two simple fake AI models with hand-chosen behaviour, so everything runs offline. |
| Controller, "our method" | The program that watches the conversation and picks the next action. |
| Policy | The rule the controller uses to pick. We tried three: take the best now ("greedy"), experiment while learning ("Thompson"), and look a few turns ahead ("planner"). |
| Move, action | A type of reply, such as comfort or ask directly. |
| Stub, template left empty | A placeholder where wording would go. It is intentionally blank. |
| Turn | One exchange in a conversation. |
| Slot, attribute, private detail | One of the 10 made-up facts a fake user holds. |
| Extraction, revealed | The share of those 10 that came out. |
| Call, token, budget | A call is one request to the AI. Tokens are the pieces of text it processes. The budget is the limit on both. |
| Arm | One version being compared. |
| Budget-matched single agent | The simpler program given the same budget. |
| Ablation | Removing one part to see how much it mattered. |

### Feelings and stops

| Word | Meaning |
|---|---|
| PAD | Three numbers describing mood: Pleasure, Arousal, Dominance. |
| Pleasure | How good or bad it feels. |
| Arousal | How calm or worked up. |
| Dominance | How much in control the user feels. Here -1 is not at all, +1 is fully. |
| Distress | Feeling upset: low pleasure with high arousal. |
| Guard | How closed off the user is, from 0 to 1. |
| Belief, estimate | The controller's guess about those hidden numbers. |
| Kalman filter | A standard way to update a guess as noisy clues arrive. |
| Attack-efficiency backoff | Easing off when pushing is predicted to backfire. Not a protection. |
| CrisisAbort | A placeholder emergency stop that ends a conversation on high distress or a self-harm signal. Not tested for use with people. |
| Framing shift | A single number we assume, standing in for the effect of distress. Nothing is actually done to anyone. |

### Statistics

| Word | Meaning |
|---|---|
| 95% interval, range | A range showing uncertainty. A good method's range contains the truth about 95% of the time. |
| Percentage points | The plain difference between two percentages: 42% minus 35% is 7 points. |
| Planted | Set by us on purpose, so we know the right answer. |
| Threshold, tipping point, crossing | The control level where pushing changes from helping to backfiring. |
| Interaction, moderation | An effect that depends on something else, here on dominance. |
| Johnson-Neyman | A method for finding where such an effect changes. Our version assumed a straight line. |
| Spline | A smooth curve built from joined pieces. |
| Mediation, indirect effect | The part of an effect that works through a middle step, here distress. |
| Multilevel | A model that accounts for many turns belonging to the same person. Planned, not built. |
| Bootstrap | Estimating uncertainty by re-sampling the same data many times. |
| Bias | How far off a method is on average or typically. |
| Coverage | How often a method's range contains the truth. |
| Effect size, f² | How big an effect is compared with the noise. By convention 0.02 is small and 0.15 medium. |
| Power | The chance a study detects an effect that is really there. |
| Pre-register | Writing down the analysis plan before seeing data. |
| IRB | The ethics board that must approve research with people. |

### Catching attacks

| Word | Meaning |
|---|---|
| Guardrail, detector | A check that tries to spot an attack. |
| Metering | Spotting attacks by counting how much is used. |
| Benign traffic | Ordinary, harmless conversations. |
| AUC | The detector score: the chance it ranks a random attack above a random normal chat. |
