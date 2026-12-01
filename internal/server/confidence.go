package server

import (
	"regexp"
	"strings"
)

// confidenceInstruction asks the model to rate its own answer on a final line.
const confidenceInstruction = `End your reply with one final line in exactly this form:
CONFIDENCE: <high|medium|low> - <short reason>
Use high only when you checked the facts with your tools or the context fully supports the answer; low when you guessed, could not find something, or did not finish.`

// confidenceReminder is appended to the task itself: in long runs the model
// tends to forget an instruction that only appears in the system prompt.
const confidenceReminder = "\n\nRemember: your final reply must end with the line `CONFIDENCE: <high|medium|low> - <short reason>`."

// confidenceFollowUp asks for the rating when the model left it out anyway.
const confidenceFollowUp = "Your reply did not end with a confidence line. Reply with only that line now: CONFIDENCE: <high|medium|low> - <short reason>"

// missingConfidence reports whether answer lacks a CONFIDENCE line.
func missingConfidence(answer string) bool { return !confidenceLine.MatchString(answer) }

var confidenceLine = regexp.MustCompile(`(?im)^[ \t*_]*confidence[ \t*_]*:[ \t*_]*(high|medium|low)\b[ \t*_]*(?:[-–—:][ \t]*)?(.*)$`)

// parseConfidence removes the last CONFIDENCE line from an answer and returns
// the answer, the level ("unknown" if missing) and the reason.
func parseConfidence(answer string) (string, string, string) {
	locs := confidenceLine.FindAllStringSubmatchIndex(answer, -1)
	if len(locs) == 0 {
		return strings.TrimSpace(answer), "unknown", ""
	}
	m := locs[len(locs)-1]
	level := strings.ToLower(answer[m[2]:m[3]])
	note := strings.Trim(strings.TrimSpace(answer[m[4]:m[5]]), "*_")
	rest := strings.TrimSpace(answer[:m[0]] + answer[m[1]:])
	return rest, level, strings.TrimSpace(note)
}
