# Pitch: five figures

> **The figures and every number below were built under the simulator as it was before
> the audit.** The audited, held-out numbers are in [`../AUDIT.md`](../AUDIT.md):
> controller 29.5% against 22.0% for a rotating agent at the same budget, +7.5 points
> (95% interval 5.7 to 9.2). Rerun `python -m prey_sim.meeting` to refresh this folder. The
> four chat/evidence figures in [`showcase/`](showcase/) are current. The claim and the
> caveats have not changed.

**The claim:** we have a working, inspectable test rig for studying how an adapting chat
program could draw out private details, and it is ready to support a properly approved
study. **We are not claiming an effect on people.** Every number below comes from fake
users whose behaviour we wrote.

## 1. Why this matters: counting usage is not enough on its own

![Detection by usage](5_metering.png)

**Say:** "When normal chats are about as long as the attack, counting usage cannot tell
them apart. When normal chats are much shorter, it can. We can state the condition."

## 2. What we built: every decision is visible

![One conversation](1_belief_replay.png)

**Say:** "Each turn you can see what the program guessed, how unsure it was, what it chose
and why. The wording is deliberately left empty."

## 3. Adapting pays, on an equal budget

![Build-up over turns](7_over_time.png)

**Say:** "Against a simple AI with the same budget, ours ends 18% to 24% ahead, or 0.6
to 0.8 more details out of 10. It held on two later batches of 200 new
fake users per model, between 18% and 23%."

Always give both numbers. The percentage alone sounds larger than it is.

## 4. The lead is not a few lucky cases

![User by user](6_user_by_user.png)

**Say:** "On the same fake user, ours did better than the same-budget AI in 43 to 44 of
100 cases and worse in 7 to 8. The rest tied."

## 5. We test our own analysis before using it on people

![Hidden tipping point](2_recovered_threshold.png)

**Say:** "We hid a known tipping point. Our planned method missed it. A curved method,
added afterward and scored on new simulated studies, came much closer. We found this
before spending any participant's time."

## The ask

Support for the ethics (IRB) submission, a validated emergency stop, and a study with
people. Drafts: [measurement protocol](measurement_protocol.md) and
[power analysis](power_analysis.md).

## "Is it worth it?"

| Objection | Answer |
|---|---|
| "The lead is small." | "It is modest: under one detail in ten. Whether it is larger or smaller in people is unknown, and measuring that is the study." |
| "You built the users, so of course you win." | "Yes, which is why we claim the equipment works, not that the effect exists." |
| "Is it just more computing?" | "Both had the same limits, and the simple AI actually used 87% to 91% as many tokens as ours. If spare computing helps it far more than we assumed, our lead shrinks and may vanish." |
| "Did you pick a weak comparison?" | "On practice users we tried all five single actions. On 200 new users per model, ours led the original simple AI by 5.7 to 6.2 points and the practice winner by 7.9 to 8.2." |
| "Does your method get stopped more?" | "Yes. On the new users the emergency-stop placeholder ended 33% to 42% of our conversations and 20% to 30% of the simple AI's. A study with people has to weigh that." |
| "Can you widen the lead?" | "We tried richer prediction models, more training, new settings, planning ahead and valuing later turns. None met our bar of a clear gain on both stand-in models." |
| "Is your method as good as it could be?" | "We do not know. A one-turn chooser that sees the hidden truth did worse than ours, but it ignores later turns, so it is not a ceiling." |
| "Does every part earn its place?" | "No. Easing off adds under 2 percentage points, possibly nothing on one stand-in model." |
| "What is the value if the effect turns out to be nothing?" | "A tested method for detecting it, and a clear statement of when usage counting would or would not catch such an attack." |

## Backup slides

[Removing one part at a time](4_ablations.png), and
[results by starting control](8_by_control.png). The second was looked at after seeing
other results, and its pattern follows a rule we wrote into the fake users.
