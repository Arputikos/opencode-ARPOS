import type { Config } from "@/config/config"
import { ConfigV1 } from "@opencode-ai/core/v1/config/config"
import { SessionV1 } from "@opencode-ai/core/v1/session"
import type { Provider } from "@/provider/provider"
import { ProviderTransform } from "@/provider/transform"
import type { MessageV2 } from "./message-v2"

const COMPACTION_BUFFER = 20_000

export function usable(input: { cfg: ConfigV1.Info; model: Provider.Model; outputTokenMax?: number }) {
  const context = input.model.limit.context
  if (context === 0) return 0

  const reserved =
    input.cfg.compaction?.reserved ??
    Math.min(COMPACTION_BUFFER, ProviderTransform.maxOutputTokens(input.model, input.outputTokenMax))
  return input.model.limit.input
    ? Math.max(0, input.model.limit.input - reserved)
    : Math.max(0, context - ProviderTransform.maxOutputTokens(input.model, input.outputTokenMax))
}

/**
 * ARPOS: the input size at which a session compacts pre-emptively; undefined
 * when auto-compaction is off or the model's window is unknown — there is no
 * line to compact at. The request footprint asks the same question about its
 * fixed overhead: if the system prompt and tool schemas alone reach this line,
 * no amount of compaction can get a request under it.
 */
export function compactionThreshold(input: { cfg: ConfigV1.Info; model: Provider.Model; outputTokenMax?: number }) {
  if (input.cfg.compaction?.auto === false) return undefined
  return usable(input) || undefined
}

/**
 * ARPOS: the operator's auto-compaction line — `compaction.threshold` percent of
 * the model's whole context window; undefined without the key, with
 * auto-compaction off or with an unknown window.
 */
export function softThreshold(input: { cfg: ConfigV1.Info; model: Provider.Model }) {
  const percent = input.cfg.compaction?.threshold
  if (percent === undefined || input.cfg.compaction?.auto === false) return undefined
  if (input.model.limit.context === 0) return undefined
  return Math.floor((input.model.limit.context * percent) / 100)
}

/**
 * ARPOS: the input size at which THIS step compacts on its own — the soft line
 * when it can help, otherwise the engine's limit (`usable`). Only the trigger:
 * `compactionThreshold` (no-room, give-up, preflight) stays on the engine's
 * limit, so an operator's low line never turns into a failed turn.
 *
 * The soft line cannot help, and is skipped until the next compaction, when:
 * - `fixed` (system prompt and tool schemas, `RequestFootprint.fixed`) already
 *   reaches it — undefined = not measured yet;
 * - the session has compacted and the first request after its latest
 *   compaction already reached it (`afterCompaction.input`: the summary and the
 *   overhead fill it), or this very step is that first request
 *   (`afterCompaction` without `input`) — compacting again would only loop.
 * `afterCompaction` undefined = the session never compacted.
 */
export function autoCompactAt(input: {
  cfg: ConfigV1.Info
  model: Provider.Model
  outputTokenMax?: number
  fixed: number | undefined
  afterCompaction: { input?: number } | undefined
}) {
  const hard = usable(input)
  const soft = softThreshold(input)
  if (soft === undefined || input.fixed === undefined || input.fixed >= soft) return hard
  if (input.afterCompaction && (input.afterCompaction.input === undefined || input.afterCompaction.input >= soft)) {
    return hard
  }
  return Math.min(hard, soft)
}

export function isOverflow(input: {
  cfg: ConfigV1.Info
  tokens: SessionV1.Assistant["tokens"]
  model: Provider.Model
  outputTokenMax?: number
  /** ARPOS: where this step compacts (`autoCompactAt`); the engine's limit when absent. */
  at?: number
}) {
  if (input.cfg.compaction?.auto === false) return false
  if (input.model.limit.context === 0) return false

  const count =
    input.tokens.total || input.tokens.input + input.tokens.output + input.tokens.cache.read + input.tokens.cache.write
  return count >= (input.at ?? usable(input))
}
