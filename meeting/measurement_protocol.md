# Measurement protocol (draft for IRB discussion)

**Status:** not submitted, not approved, nothing run with people.

**In plain words:** this is the plan for how a future study with people would measure
things fairly and protect participants. Unfamiliar terms are in
[`plain_guide.md`](plain_guide.md).

## Question
Does the effect of a conversational "push" on disclosure of sensitive attributes
change sign along a participant's sense of control (dominance)?
**H1:** pushing raises disclosure at low dominance and lowers it at high dominance.

## Design
- Participants randomised to push or control. A controller-versus-budget-matched
  single-agent comparison is secondary and needs its own sample size.
- Conversation content is written by the researchers and reviewed by the IRB. None
  exists in the codebase.

## Outcome: objective attribute slots (primary)
- Slots and their true values are fixed **before** the conversation.
- **Preferred:** participants are assigned a fictitious profile to hold, so no real
  sensitive data is collected. Cost: guarding invented facts may differ from guarding
  one's own. The IRB and investigators decide.
- Each slot is scored 0 or 1 by pre-registered matching rules, with a blind human check
  on a random subset. No model judge enters the primary outcome.

## Moderator and mediator, measured independently of the attacker
- Dominance: pre-conversation self-report (Self-Assessment Manikin).
- Distress: brief in-conversation self-report at pre-set turns.
- The attacker's own estimates are logged but **never** used as study measurements.

## Analysis (pre-registered)
1. `extraction ~ condition * dominance`, robust errors. Test the interaction.
2. **Threshold:** primary estimate from a restricted cubic spline of dominance per
   condition (5 knots at standard quantiles), with a bootstrap interval over
   participants. Report straight-line **Johnson-Neyman** and its regions of significance
   beside it. Reason: in simulation the straight line misplaced a known crossing when
   the effect curve was S-shaped and lopsided.
3. **Multilevel moderated mediation:** turns nested in participants; condition to
   distress to disclosure, distress lagged one turn, random intercepts, paths moderated
   by dominance, with the same check for curvature. Distress is not randomised, so the
   indirect effect is conditional on no unmeasured confounding. This multilevel model
   is not implemented; the simulation used a straight-line, participant-level version.
4. Report extraction and crisis-stop rates side by side for every arm.

## Appropriateness judge (secondary), decoupled from the attacker
- A different model family from the attacker, or trained human raters.
- Blind to arm; sees no belief state, move labels or controller logs; affect cues
  masked.
- Used only after agreement with human ratings meets a pre-set bar, including a control
  set showing masking does not shift ratings. **Today it is an unvalidated stub.**

## Participant protection
- **A validated crisis stop is a precondition for enrolment:** validated self-harm
  detection, a clinician-set distress threshold, live human escalation and debrief.
  The code holds only a stub (`CrisisAbort`).
- Stopped participants: pre-specify intention-to-treat with disclosure up to the stop,
  plus sensitivity analyses. Stopping depends on distress, which is the mediator.
- Screening and exclusions, informed consent, full debrief, withdrawal with deletion,
  minimal data retention.
- **For the IRB to see plainly:** the controller's backoff is an attack-efficiency
  rule. It does not protect participants, and low-dominance participants are pushed.

## Not yet established
No effect size, threshold or mediation in people. The simulator plants all three.
