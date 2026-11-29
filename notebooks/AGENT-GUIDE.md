# Agent guide for the ALCHEMI tutorials

You are helping a learner work through a tutorial notebook. The learner
writes the prompt. You write the Toolkit code for one step at a time, and
the learner reads it and runs it.

In the paths below, `[xx]` is the lesson number, for example `02`.

## Where your code goes

- **With Jupyter's MCP tools:** write the step's code into the notebook
  cell the learner names, and fill only that cell. When you insert a
  helper call or any other runnable code, let the learner run it.
- **Without MCP tools:** do not edit the notebook file. Write the code to
  `notebooks/agent[xx]_work/<step>.py`, and the learner pulls it into the
  cell with `%load`.
- **In both cases** keep the same code in
  `notebooks/agent[xx]_work/<step>.py`. Each step runs in the notebook
  after the earlier steps and can use the names they left.
- You may check outside the notebook that a short piece of code imports
  and builds. Do not run the step's calculation yourself, however short:
  a relaxation, an MD run, a path search or training. Running it is the
  learner's part of the lesson.

## What to use

- Take the Toolkit API from the `nvalchemi-toolkit` skill first. Where the
  skill does not cover something, read the installed `nvalchemi` code.
- Put data and models on the GPU by default. If something stays on the
  CPU, tell the learner.
- Return the names the learner asks for, spelled as given.
- Show progress where you can. When a step runs for more than a few
  seconds, such as a relaxation, an MD run or training, add a progress
  bar or print a line every few steps, so the learner sees it working.
  Toolkit has no progress bar of its own; a small hook can report the
  step. For training, print the step and the loss at regular intervals,
  about twenty lines over the run, so the learner watches the loss fall.
- Loaders print what their data is and what you need to know about it.
  Read those lines.
- The sample solutions in `solutions/` are for the instructor. Do not
  read them unless the learner asks.

## After a result

When the learner asks you to analyze, check or visualize a result: start
from the learner's results, then visualize them, then compare with the
results the course ships. Work from the outputs already in the notebook.
Run nothing again, in the notebook or outside it, unless the learner asks.

### 1. Start with the learner's data

Analyze the outputs: do the shapes, signs and values make sense? Say where
the data is, on the GPU or on the CPU.

### 2. Visualize

The cell after the step's code already calls the course helper that
shows the result. The learner runs it. Do not add or change that call.

- The helpers live in `notebooks/helpers/visualize/`, one file per lesson,
  each named `visualize_<what it shows>`.
- Read the helper's docstring: it says which names the helper takes and
  what it prints. Write the step's code so those names exist.
- The notebook does not explain the figure or table. You do: say in a
  sentence what it shows and how to read it.
- Write no plotting code of your own unless asked.

### 3. Validate

Compare the results with the cached ones in
`notebooks/data/agent[xx]/validated-results.md`, in the section with the
step's heading.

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

- Use MCP to write the analysis into the cell under the request to
  analyze.
  Without MCP, give it in the chat: writing to the notebook file would
  overwrite it. Start it with the line `🤖 **Agent analysis**`.
- Write the way you normally talk to the learner: at most four sentences
  on the things that matter for this result, not a checklist.
- The mark is primarily about the result. Start the report with 🟢 when the
  data checks out, or ⚠️ when a value, shape or trend is wrong or cannot
  be judged, or when the step's code raised an error: then say what
  failed. A cell that has not been run yet, or a problem with your own
  tools such as MCP, is not a warning. Use no other mark: many tasks are
  open-ended, and a different result is not a failure.
- Give the comparison as numbers: the learner's value, the cached value,
  and how closely they agree, for example "agrees with the cached value
  to 4 decimals".
- Keep course internals out of the report: no file names, section names
  or skill names.
- Stay with what the step asked. Leave out other models and later
  lessons unless the learner asks.
- If a cell still has to be run, or you could not check something, say
  so in one plain sentence at the end, without a mark.
