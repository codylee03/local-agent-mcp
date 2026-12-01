package main

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

// approxTokens estimates tokens from text length (about 4 characters each).
func approxTokens(s string) int64 { return int64(len(s)+3) / 4 }

func renderReport(outcomes []Outcome, total time.Duration) string {
	var b strings.Builder
	pass := 0
	var prompt, compl, answerTok int64
	for _, o := range outcomes {
		if o.Pass {
			pass++
		}
		prompt += o.PromptTok
		compl += o.ComplTok
		answerTok += approxTokens(o.Answer)
	}

	fmt.Fprintf(&b, "# local-agent evaluation\n\n")
	fmt.Fprintf(&b, "Run %s, %d tasks, %.0fs total.\n\n", time.Now().Format("2006-01-02 15:04"), len(outcomes), total.Seconds())
	fmt.Fprintf(&b, "## Summary\n\n")
	fmt.Fprintf(&b, "- **Passed:** %d / %d\n", pass, len(outcomes))
	fmt.Fprintf(&b, "- **Local tokens:** %d prompt, %d completion\n", prompt, compl)
	fmt.Fprintf(&b, "- **Tokens Claude receives instead:** about %d (answer text)\n", answerTok)
	if prompt > 0 {
		fmt.Fprintf(&b, "- **Rough Claude tokens avoided:** about %d. This counts everything the local model read; Claude doing the work itself would usually read less, so treat it as an upper bound.\n", prompt-answerTok)
	}
	b.WriteString("\n")

	// Per tool.
	type agg struct {
		n, pass, steps int
		dur            time.Duration
	}
	byTool := map[string]*agg{}
	for _, o := range outcomes {
		a := byTool[o.Task.Tool]
		if a == nil {
			a = &agg{}
			byTool[o.Task.Tool] = a
		}
		a.n++
		a.steps += o.Steps
		a.dur += o.Duration
		if o.Pass {
			a.pass++
		}
	}
	tools := make([]string, 0, len(byTool))
	for t := range byTool {
		tools = append(tools, t)
	}
	sort.Strings(tools)
	b.WriteString("| Tool | Passed | Avg steps | Avg time |\n| --- | --- | --- | --- |\n")
	for _, t := range tools {
		a := byTool[t]
		fmt.Fprintf(&b, "| %s | %d / %d | %.1f | %.1fs |\n", t, a.pass, a.n, float64(a.steps)/float64(a.n), a.dur.Seconds()/float64(a.n))
	}

	// Confidence calibration: is "high" actually right more often?
	b.WriteString("\n## Confidence vs. result\n\n| Confidence | Passed | Failed |\n| --- | --- | --- |\n")
	conf := map[string][2]int{}
	for _, o := range outcomes {
		c := o.Confidence
		if c == "" {
			c = "unknown"
		}
		v := conf[c]
		if o.Pass {
			v[0]++
		} else {
			v[1]++
		}
		conf[c] = v
	}
	for _, c := range []string{"high", "medium", "low", "unknown"} {
		if v, ok := conf[c]; ok {
			fmt.Fprintf(&b, "| %s | %d | %d |\n", c, v[0], v[1])
		}
	}

	b.WriteString("\n## Tasks\n\n| Task | Tool | Result | Confidence | Steps | Time | Local tokens |\n| --- | --- | --- | --- | --- | --- | --- |\n")
	for _, o := range outcomes {
		result := "✅ pass"
		if !o.Pass {
			result = "❌ " + escape(strings.Join(o.Reasons, "; "))
		}
		stopped := ""
		if o.StoppedEarly {
			stopped = " (stopped early)"
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %d%s | %.1fs | %d |\n",
			o.Task.ID, o.Task.Tool, result, o.Confidence, o.Steps, stopped, o.Duration.Seconds(), o.PromptTok+o.ComplTok)
	}

	b.WriteString("\n## Answers\n")
	for _, o := range outcomes {
		fmt.Fprintf(&b, "\n### %s\n\n", o.Task.ID)
		if o.Err != "" {
			fmt.Fprintf(&b, "Error: `%s`\n", strings.ReplaceAll(o.Err, "`", "'"))
			continue
		}
		if len(o.FilesWritten) > 0 {
			fmt.Fprintf(&b, "Files written: %s\n\n", strings.Join(o.FilesWritten, ", "))
		}
		fmt.Fprintf(&b, "```\n%s\n```\n", strings.ReplaceAll(o.Answer, "```", "'''"))
	}
	return b.String()
}

func escape(s string) string { return strings.ReplaceAll(s, "|", "\\|") }
