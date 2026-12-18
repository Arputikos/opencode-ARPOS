import { describe, expect, test } from "bun:test"
import { SessionCompaction } from "../../src/session/compaction"
import { SessionPrompt } from "../../src/session/prompt"
import { MessageV2 } from "../../src/session/message-v2"
import type { SessionV1 } from "@opencode-ai/core/v1/session"
import type { ConfigV1 } from "@opencode-ai/core/v1/config/config"
import type { Provider } from "../../src/provider/provider"
import { autoCompactAt, compactionThreshold, isOverflow, softThreshold, usable } from "../../src/session/overflow"

// Pure decision logic behind the two overflow patches. Kept separate from
// `compaction.test.ts` because those tests need a real temp directory and this
// file deliberately needs nothing at all.
describe("session overflow guard", () => {
  describe("SessionPrompt.nextOverflowCompaction", () => {
    // Small fixed overhead, threshold 252k (gpt-5.6 on a ChatGPT subscription:
    // input 272k minus the 20k compaction buffer).
    const roomy = { fixed: 20_000, threshold: 252_000 }

    test("allows exactly one compaction — normal recovery", () => {
      expect(SessionPrompt.nextOverflowCompaction({ ...roomy, consecutive: 0 })).toEqual({
        action: "compact",
        consecutive: 1,
      })
    })

    test("gives up when the request built from the compacted conversation needs compacting again", () => {
      // Counts our own pre-emptive compactions too: the production loop never
      // saw a single provider rejection — every step was simply over the
      // threshold again.
      expect(SessionPrompt.nextOverflowCompaction({ ...roomy, consecutive: 1 })).toEqual({
        action: "give-up",
        consecutive: 2,
      })
    })

    test("terminates — the production loop compacted until the operator stopped it", () => {
      // Drive it the way runLoop does when every step asks for a compaction.
      let consecutive = 0
      let compactions = 0
      for (let i = 0; i < 100; i++) {
        const next = SessionPrompt.nextOverflowCompaction({ ...roomy, consecutive })
        consecutive = next.consecutive
        if (next.action !== "compact") break
        compactions++
      }
      expect(compactions).toBe(1)
    })

    test("refuses even the first compaction when the fixed overhead alone reaches the threshold", () => {
      // The ElevenLabs case: ~325k of system prompt + tool schemas against a
      // 252k threshold. Compaction only shrinks the conversation, so it can
      // never get the request under the line.
      expect(SessionPrompt.nextOverflowCompaction({ fixed: 325_000, threshold: 252_000, consecutive: 0 })).toEqual({
        action: "no-room",
        consecutive: 0,
      })
      expect(SessionPrompt.nextOverflowCompaction({ fixed: 252_000, threshold: 252_000, consecutive: 0 }).action).toBe(
        "no-room",
      )
    })

    test("without auto-compaction there is no threshold to compare the overhead with", () => {
      expect(
        SessionPrompt.nextOverflowCompaction({ fixed: 325_000, threshold: undefined, consecutive: 0 }).action,
      ).toBe("compact")
    })
  })

  describe("compactionThreshold", () => {
    const cfg = {} as ConfigV1.Info
    const model = (limit: Provider.Model["limit"]) => ({ limit }) as Provider.Model

    test("input limit minus the compaction buffer", () => {
      expect(compactionThreshold({ cfg, model: model({ context: 400_000, input: 272_000, output: 128_000 }) })).toBe(
        252_000,
      )
    })

    test("no threshold when the window is unknown — never a negative one", () => {
      // A model from the config without `limit` has context 0. A threshold of
      // 0 − 32k made every provider rejection end in a bogus "no room".
      expect(compactionThreshold({ cfg, model: model({ context: 0, output: 0 }) })).toBeUndefined()
      expect(
        SessionPrompt.nextOverflowCompaction({
          fixed: 20_000,
          threshold: compactionThreshold({ cfg, model: model({ context: 0, output: 0 }) }),
          consecutive: 0,
        }).action,
      ).toBe("compact")
    })
  })

  describe("compaction.threshold — the operator's soft auto-compaction line", () => {
    const cfg = (compaction?: ConfigV1.Info["compaction"]) => ({ compaction }) as ConfigV1.Info
    const model = (limit: Provider.Model["limit"]) => ({ limit }) as Provider.Model
    // No `limit.input`: the engine's limit is the window minus the output reserve.
    const plain = model({ context: 200_000, output: 32_000 })
    // With `limit.input`: the engine's limit is the input limit minus the buffer.
    const capped = model({ context: 400_000, input: 272_000, output: 128_000 })
    const tokens = (input: number) => ({ input, output: 0, reasoning: 0, cache: { read: 0, write: 0 } })
    const at = (c: ConfigV1.Info, m: Provider.Model, fixed: number | undefined, afterCompaction?: { input?: number }) =>
      autoCompactAt({ cfg: c, model: m, fixed, afterCompaction })

    test("is a percent of the whole context window, with and without an input limit", () => {
      expect(softThreshold({ cfg: cfg({ threshold: 50 }), model: plain })).toBe(100_000)
      expect(softThreshold({ cfg: cfg({ threshold: 50 }), model: capped })).toBe(200_000)
      expect(at(cfg({ threshold: 50 }), plain, 20_000)).toBe(100_000)
      expect(at(cfg({ threshold: 50 }), capped, 20_000)).toBe(200_000)
      expect(
        isOverflow({
          cfg: cfg({ threshold: 50 }),
          model: plain,
          tokens: tokens(100_000),
          at: at(cfg({ threshold: 50 }), plain, 20_000),
        }),
      ).toBe(true)
      expect(
        isOverflow({
          cfg: cfg({ threshold: 50 }),
          model: plain,
          tokens: tokens(99_999),
          at: at(cfg({ threshold: 50 }), plain, 20_000),
        }),
      ).toBe(false)
    })

    test("without the key the session compacts exactly where it did before", () => {
      for (const m of [plain, capped]) {
        expect(softThreshold({ cfg: cfg(), model: m })).toBeUndefined()
        expect(at(cfg(), m, 20_000)).toBe(usable({ cfg: cfg(), model: m }))
        expect(at(cfg({}), m, undefined, {})).toBe(usable({ cfg: cfg({}), model: m }))
      }
      expect(isOverflow({ cfg: cfg(), model: plain, tokens: tokens(168_000) })).toBe(true)
      expect(isOverflow({ cfg: cfg(), model: plain, tokens: tokens(167_999) })).toBe(false)
    })

    test("never later than the engine's own limit", () => {
      expect(at(cfg({ threshold: 100 }), plain, 20_000)).toBe(168_000)
      expect(at(cfg({ threshold: 90 }), capped, 20_000)).toBe(252_000)
    })

    test("none with auto-compaction off or an unknown window", () => {
      expect(softThreshold({ cfg: cfg({ auto: false, threshold: 50 }), model: plain })).toBeUndefined()
      expect(softThreshold({ cfg: cfg({ threshold: 50 }), model: model({ context: 0, output: 0 }) })).toBeUndefined()
    })

    test("skipped while the fixed overhead is unknown or already reaches it", () => {
      expect(at(cfg({ threshold: 50 }), plain, undefined)).toBe(168_000)
      expect(at(cfg({ threshold: 50 }), plain, 100_000)).toBe(168_000)
      expect(at(cfg({ threshold: 50 }), plain, 99_999)).toBe(100_000)
    })

    test("skipped until the next compaction when the summary and the overhead already fill it — no loop", () => {
      const c = cfg({ threshold: 50 })
      // The first request after the compaction is the one that tells: it is
      // never compacted on the soft line itself…
      expect(at(c, plain, 20_000, {})).toBe(168_000)
      // …and once it came in at or over the line, nor is anything after it.
      expect(at(c, plain, 20_000, { input: 100_000 })).toBe(168_000)
      expect(at(c, plain, 20_000, { input: 120_000 })).toBe(168_000)
      // Under the line, the soft line is back.
      expect(at(c, plain, 20_000, { input: 40_000 })).toBe(100_000)
    })

    test("the guards that end a turn stay on the engine's limit", () => {
      const c = cfg({ threshold: 30 })
      const hard = compactionThreshold({ cfg: c, model: plain })
      expect(hard).toBe(168_000)
      // An overhead over the operator's line is not "no room" — only one over the engine's limit is.
      expect(SessionPrompt.nextOverflowCompaction({ fixed: 90_000, threshold: hard, consecutive: 0 }).action).toBe(
        "compact",
      )
      expect(SessionPrompt.nextOverflowCompaction({ fixed: 168_000, threshold: hard, consecutive: 0 }).action).toBe(
        "no-room",
      )
    })
  })

  describe("SessionCompaction.afterLatestCompaction", () => {
    let n = 0
    const assistant = (created: number, input: number, extra: Partial<SessionV1.Assistant> = {}) =>
      ({
        info: {
          id: `msg_${String(++n).padStart(4, "0")}`,
          role: "assistant",
          time: { created, completed: created },
          finish: "stop",
          tokens: { input, output: 10, reasoning: 0, cache: { read: 5, write: 3 } },
          ...extra,
        },
        parts: [],
      }) as unknown as SessionV1.WithParts

    test("undefined for a session that never compacted", () => {
      expect(SessionCompaction.afterLatestCompaction([assistant(1, 100), assistant(2, 200)])).toBeUndefined()
    })

    test("no input while nothing came after the latest compaction", () => {
      expect(SessionCompaction.afterLatestCompaction([assistant(1, 100), assistant(2, 50, { summary: true })])).toEqual(
        {},
      )
    })

    test("the input of the first request after the LATEST compaction, in any message order", () => {
      const messages = [
        assistant(30, 900),
        assistant(10, 50, { summary: true }),
        assistant(20, 60, { summary: true }),
        assistant(25, 700),
        assistant(5, 400),
        assistant(15, 800),
      ]
      // prompt + cache read + cache write
      expect(SessionCompaction.afterLatestCompaction(messages)).toEqual({ input: 708 })
    })

    test("a failed or unfinished summary is no compaction", () => {
      expect(
        SessionCompaction.afterLatestCompaction([
          assistant(1, 100),
          assistant(2, 50, {
            summary: true,
            error: { name: "UnknownError", data: { message: "x" } } as SessionV1.Assistant["error"],
          }),
          assistant(3, 60, { summary: true, finish: undefined }),
        ]),
      ).toBeUndefined()
    })
  })

  describe("SessionPrompt.isEmptyStep", () => {
    const base = { id: "prt_1", sessionID: "ses_1", messageID: "msg_1" } as const
    const markers = [
      { ...base, type: "step-start" },
      { ...base, type: "step-finish", reason: "length" },
    ] as unknown as SessionV1.Part[]

    test("only step markers and finish=length is empty — the luna production case", () => {
      expect(SessionPrompt.isEmptyStep({ parts: markers, finish: "length" })).toBe(true)
    })

    test("finishes that explain nothing count too: other, unknown, none", () => {
      for (const finish of ["other", "unknown", undefined]) {
        expect(SessionPrompt.isEmptyStep({ parts: markers, finish })).toBe(true)
      }
    })

    test("an empty reply with its own explanation is not ours to report", () => {
      // content-filter, or an empty `stop` after tool results — the request's
      // size has nothing to do with it; the orchestrator reports it neutrally.
      for (const finish of ["content-filter", "stop", "tool-calls", "error"]) {
        expect(SessionPrompt.isEmptyStep({ parts: markers, finish })).toBe(false)
      }
    })

    test("an empty text part is still nothing", () => {
      const parts = [{ ...base, type: "text", text: "" }] as unknown as SessionV1.Part[]
      expect(SessionPrompt.isEmptyStep({ parts, finish: "length" })).toBe(true)
    })

    test("text, reasoning or a tool call is something", () => {
      for (const part of [
        { ...base, type: "text", text: "Hi" },
        { ...base, type: "reasoning", text: "…" },
        { ...base, type: "tool", tool: "bash" },
      ]) {
        expect(SessionPrompt.isEmptyStep({ parts: [part] as unknown as SessionV1.Part[], finish: "length" })).toBe(
          false,
        )
      }
    })
  })

  describe("SessionPrompt.shouldDropStaleOverflowCompaction", () => {
    test("drops an overflow compaction queued under a different model", () => {
      // The production case: the verdict was earned by gpt-5.4-mini (400k window),
      // the queued compaction was picked up after a swap to gpt-5.6-luna (1.05M)
      // on a ~501-token conversation.
      expect(SessionPrompt.shouldDropStaleOverflowCompaction({ overflow: true, modelChangedSinceQueued: true })).toBe(
        true,
      )
    })

    test("runs an overflow compaction when the model is still the one that was refused", () => {
      expect(SessionPrompt.shouldDropStaleOverflowCompaction({ overflow: true, modelChangedSinceQueued: false })).toBe(
        false,
      )
    })

    test("never drops an ordinary compaction, model change or not", () => {
      // `overflow: false` is our own token accounting — a statement about the
      // conversation, which no model swap can invalidate.
      for (const modelChangedSinceQueued of [true, false]) {
        expect(SessionPrompt.shouldDropStaleOverflowCompaction({ overflow: false, modelChangedSinceQueued })).toBe(
          false,
        )
      }
    })
  })

  describe("SessionPrompt.isOverflowCompactionCarrier", () => {
    const MODEL_A = { providerID: "openai", modelID: "gpt-5.4-mini" }
    const MODEL_B = { providerID: "openai", modelID: "gpt-5.6-luna" }
    const carrier = (
      model: { providerID: string; modelID: string },
      part: { type: string; overflow?: boolean } = { type: "compaction", overflow: true },
    ) => ({
      info: { role: "user", model },
      parts: [part],
    })

    test("a carrier queued under another model is stale", () => {
      expect(SessionPrompt.isOverflowCompactionCarrier(carrier(MODEL_A), MODEL_B)).toBe(true)
    })

    test("the same model is not stale — the verdict still applies", () => {
      expect(SessionPrompt.isOverflowCompactionCarrier(carrier(MODEL_A), MODEL_A)).toBe(false)
    })

    test("an ordinary compaction carrier is never stale", () => {
      expect(
        SessionPrompt.isOverflowCompactionCarrier(carrier(MODEL_A, { type: "compaction", overflow: false }), MODEL_B),
      ).toBe(false)
      // `overflow` absent entirely — an older part, or our own token accounting.
      expect(SessionPrompt.isOverflowCompactionCarrier(carrier(MODEL_A, { type: "compaction" }), MODEL_B)).toBe(false)
    })

    test("never touches a message that carries content of its own", () => {
      // The carrier is a message whose ONLY part is the compaction request. A
      // message with text in it is the user talking, and dropping it would
      // delete what they said.
      expect(
        SessionPrompt.isOverflowCompactionCarrier(
          {
            info: { role: "user", model: MODEL_A },
            parts: [{ type: "text" }, { type: "compaction", overflow: true }],
          },
          MODEL_B,
        ),
      ).toBe(false)
      expect(
        SessionPrompt.isOverflowCompactionCarrier({ info: { role: "user", model: MODEL_A }, parts: [] }, MODEL_B),
      ).toBe(false)
      expect(
        SessionPrompt.isOverflowCompactionCarrier(
          { info: { role: "assistant" }, parts: [{ type: "compaction", overflow: true }] },
          MODEL_B,
        ),
      ).toBe(false)
    })
  })

  describe("SessionPrompt.findStaleOverflowCompactions", () => {
    const MODEL_A = { providerID: "openai", modelID: "gpt-5.4-mini" }
    const MODEL_B = { providerID: "openai", modelID: "gpt-5.6-luna" }
    const carrier = (id: string) => ({
      info: { id, role: "user", model: MODEL_A },
      parts: [{ type: "compaction", overflow: true }],
    })
    const summaryFor = (id: string, over: Partial<{ summary: boolean; finish: string; error: unknown }> = {}) => ({
      info: { id: `${id}-summary`, role: "assistant", parentID: id, summary: true, finish: "stop", ...over },
      parts: [{ type: "text" }],
    })
    const user = (id: string) => ({
      info: { id, role: "user", model: MODEL_A },
      parts: [{ type: "text" }],
    })

    test("finds a queued carrier once the model changed", () => {
      const stale = SessionPrompt.findStaleOverflowCompactions([user("u1"), carrier("c1")], MODEL_B)
      expect(stale).toEqual([{ id: "c1", queuedModel: MODEL_A }])
    })

    test("leaves a carrier whose compaction ALREADY RAN, model change or not", () => {
      // `filterCompacted` cuts the history AT that carrier and returns it as
      // msgs[0], with the summary right behind it. Remove it and the window
      // opens on an assistant message — Anthropic rejects the request outright
      // ("first message must use the 'user' role") for every later turn.
      const msgs = [carrier("c1"), summaryFor("c1"), user("u2")]
      expect(SessionPrompt.findStaleOverflowCompactions(msgs, MODEL_B)).toEqual([])
    })

    test("an unfinished or errored summary does not count as processed", () => {
      // Same predicate `filterCompacted` uses — the two must never disagree
      // about which carrier is spent.
      for (const over of [
        { finish: undefined as unknown as string },
        { error: { name: "APIError" } },
        { summary: false },
      ]) {
        const stale = SessionPrompt.findStaleOverflowCompactions(
          [carrier("c1"), summaryFor("c1", over), user("u2")],
          MODEL_B,
        )
        expect(stale.map((entry) => entry.id)).toEqual(["c1"])
      }
    })

    test("a summary belonging to another carrier does not protect this one", () => {
      const msgs = [carrier("c0"), summaryFor("c0"), user("u1"), carrier("c1")]
      expect(SessionPrompt.findStaleOverflowCompactions(msgs, MODEL_B).map((entry) => entry.id)).toEqual(["c1"])
    })

    test("nothing is stale while the model is unchanged", () => {
      expect(SessionPrompt.findStaleOverflowCompactions([user("u1"), carrier("c1")], MODEL_A)).toEqual([])
    })
  })

  describe("MessageV2.latest after a stale carrier is dropped", () => {
    const user = (id: string, created: number, parts: { type: string; overflow?: boolean }[] = [{ type: "text" }]) =>
      ({
        info: { id, role: "user", time: { created }, model: { providerID: "openai", modelID: "gpt-5.6-luna" } },
        parts,
      }) as never
    const assistant = (id: string, created: number) =>
      ({ info: { id, role: "assistant", time: { created } }, parts: [] }) as never

    test("re-scanning a list with the carrier removed moves lastUser back to the real message", () => {
      // What the loop does after dropping a stale carrier: the request that
      // overflowed becomes the message being answered again.
      const msgs = [user("u1", 1), assistant("a1", 2), user("carrier", 3, [{ type: "compaction", overflow: true }])]
      expect(String(MessageV2.latest(msgs).user?.id)).toBe("carrier")
      const withoutCarrier = msgs.filter((m) => (m as unknown as { info: { id: string } }).info.id !== "carrier")
      const rescan = MessageV2.latest(withoutCarrier)
      expect(String(rescan.user?.id)).toBe("u1")
      expect(rescan.tasks).toHaveLength(0)
    })
  })

  describe("SessionCompaction.continuePrompt", () => {
    test("says nothing about overflow on a routine compaction", () => {
      const text = SessionCompaction.continuePrompt({ overflow: false, hadMedia: false })
      expect(text).not.toContain("exceeded")
      expect(text).toContain("Continue if you have next steps")
    })

    test("does not invent attachments when the history had none", () => {
      // The production bug: sessions with zero attachments were told the request
      // failed "due to large media attachments", so the agent apologised to the
      // user for images that never existed.
      const text = SessionCompaction.continuePrompt({ overflow: true, hadMedia: false })
      expect(text).not.toContain("media")
      expect(text).not.toContain("attachments were too large")
      expect(text).toContain("exceeded this model's context window")
      expect(text).toContain("No attachments were involved")
    })

    test("points at the causes a compaction cannot fix", () => {
      const text = SessionCompaction.continuePrompt({ overflow: true, hadMedia: false })
      expect(text).toContain("tools/MCP servers")
      expect(text).toContain("context window is too small")
    })

    test("keeps the media guidance when media really was in context", () => {
      const text = SessionCompaction.continuePrompt({ overflow: true, hadMedia: true })
      expect(text).toContain("media files were removed from context")
      expect(text).toContain("smaller or fewer files")
    })

    test("always ends with the continue instruction", () => {
      for (const overflow of [true, false]) {
        for (const hadMedia of [true, false]) {
          expect(SessionCompaction.continuePrompt({ overflow, hadMedia })).toEndWith(
            "Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed.",
          )
        }
      }
    })
  })
})
