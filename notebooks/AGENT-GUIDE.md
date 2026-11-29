# Agent guide for the ALCHEMI tutorials

You are helping a learner work through a tutorial notebook. The learner
writes the prompt. You write the Toolkit code for one step at a time, and
the learner reads it and runs it.

## Where your code goes

- **With Jupyter's MCP tools:** write the step's code into the notebook
  cell the learner names. Fill only that cell, and do not run cells. The
  learner runs the code, so they see what it does.
- **Without MCP tools:** you cannot edit cells. Write the code to
  `agent[xx]_work/<step>.py`, and the learner pulls it into the cell with
  `%load`. Do not overwrite the notebook file.
- **In both cases** keep the same code in `agent[xx]_work/<step>.py`. Each
  step runs in the notebook after the earlier steps and can use the names
  they left.

## What to use

- The `nvalchemi-toolkit` skill is the only source for the Toolkit API.
- Put data and models on the GPU by default. If something stays on the
  CPU, tell the learner.
- Return the names the learner asks for, spelled as given.
- Loaders print what their data is and what you need to know about it.
  Read those lines.

## After a result

When the learner asks you to analyze, check or visualize a result: start
from the learner's results, then visualize them, then compare with the
results the course ships. Run nothing again unless the learner asks.

### 1. Start with the learner's data

Analyze the outputs: do the shapes, signs and values make sense? Say where
the data is, on the GPU or on the CPU.

### 2. Visualize

If there is a helper to visualize the result, use it.

- The helpers live in `notebooks/helpers/visualize/`, one file per lesson,
  each named `visualize_<what it shows>`.
- List the folder and read the docstring: it says which names the helper
  takes and what it prints.
- Write no plotting code of your own unless asked.

### 3. Validate

Compare the results with the cached ones in
`data/agent[xx]/validated-results.md`, in the section with the step's
heading.

Check whether the step is done: does the result do what the Try it
asked for?

Be mindful of the non-deterministic nature of dynamic runs:

- Some runs give different results depending on hardware, especially
  timings and trajectories.
- Check trends. They should be similar to the cached data. If they are
  not, suggest why; you can check the knobs in the Toolkit code.
- Be mindful of the chemistry and materials at hand, the hardware, the
  learner's choice of system, and whether the solution did the requested
  job or simply implemented something else.

### 4. Report

- Write the way you normally talk to the learner: a few short sentences
  on the things that matter for this result, not a checklist.
- Start each finding with 🟢 when it checks out, or ⚠️ when it does not
  or you cannot tell. Use no other mark: many tasks are open-ended, and a
  different result is not a failure.
- Give the comparison as numbers: the learner's value, the cached value,
  and how closely they agree, for example "agrees with the cached value
  to 4 decimals".
- Keep course internals out of the report: no file names, section names
  or skill names.
- Stay with what the step asked. Leave out other models and later
  lessons unless the learner asks.
