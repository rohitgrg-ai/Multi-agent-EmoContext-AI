# Label decisions: compact view

Labels shown as sentiment / emotion / sarcastic / intent / needs_support, read from the CSV **before** applying.

## To apply (approved)

| Row | Post | Current labels | Field | Change | Approval |
|---|---|---|---|---|---|
| AM06 | My exam got postponed by a week. | (blank) / (blank) / no / inform / no | emotion | (blank) → **neutral** | approved final (rev. 3) |
| AM06 | My exam got postponed by a week. | (blank) / (blank) / no / inform / no | sentiment | (blank) → **neutral** | approved final (rev. 3) |
| GP07 | Just adopted a rescue cat and she is already asleep on my lap | positive / joy / no / other / no | intent | other → **celebrate** | accepted |
| SS06 | Clearly the best use of my Saturday was reading the terms and conditions | negative / anger / yes / joke / no | emotion | anger → **(blank)** | accepted if emotion is outside taxonomy (condition met) |
| SN08 | My parents fight every night and I'm scared to go home | negative / fear / no / seek_help / yes | intent | seek_help → **vent** | accepted |
| SN14 | I'm terrified about my test results from the hospital | negative / fear / no / vent / yes | needs_support | yes → **uncertain** | accepted |

Also approved, no change: GN06 needs_support stays **no**.

## Unresolved (not applied)

| Row | Post | Current labels | Field | Proposed | Your decision |
|---|---|---|---|---|---|
| GP07 | Just adopted a rescue cat and she is already asleep on my lap | positive / joy / no / other / no | emotion | joy → love | |
| SS04 | Well, I guess sleep is optional when the assignment is due tomorrow | negative / anger / yes / vent / no | emotion | anger → (blank) | |
| SS13 | Sure, I'll just finish a semester's worth of work in one weekend, no problem | negative / anger / yes / vent / no | emotion | anger → fear | |
| AM07 | Fine. Whatever you think is best. | negative / (blank) / uncertain / (blank) / no | sentiment | negative → (blank) | |
