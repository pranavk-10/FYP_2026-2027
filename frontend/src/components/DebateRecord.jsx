// How the panel reached its conclusion: every Skeptic challenge with the Moderator's ruling, the questions that
// went to a second round, and the checks run in code (multi_agent/nodes/moderator.py, multi_agent/verification.py).

const RULING_STYLE = {
  accepted: 'text-ok bg-ok-wash border-ok/30',
  rejected: 'text-muted bg-wash border-line',
  open: 'text-caution bg-caution-wash border-caution/30',
  'not ruled': 'text-alert bg-alert-wash border-alert/30',
};

const TYPE_LABEL = {
  mimic: 'Mimic (same model)',
  ranking: 'Ranking (other organ)',
  referral: 'Referral flag',
  'watch-list': 'Watch-list',
  grounding: 'Grounding',
  own: "Skeptic's own",
};

const RELEVANCE_STYLE = {
  direct: 'text-ok',
  related: 'text-caution',
  irrelevant: 'text-alert',
};
const RELEVANCE_LABEL = { direct: 'Bears on the claim', related: 'Topic only', irrelevant: 'Off-topic' };

function rulingLabel(c, rounds) {
  if (c.ruling === 'open') return c.system_rule === 'for the clinician' ? 'For the clinician' : 'Unresolved';
  const r = c.ruling.charAt(0).toUpperCase() + c.ruling.slice(1);
  return c.carried && rounds > 1 && c.round_ruled > 1 ? `${r} in round ${c.round_ruled}` : r;
}

/** Reason text without the bracketed system note, plus the note on its own (shown in a smaller line). */
function splitReason(reason = '') {
  const i = reason.indexOf(' [System');
  return i < 0 ? [reason, ''] : [reason.slice(0, i), reason.slice(i + 1).replace(/^\[System:\s*/, '').replace(/\]$/, '')];
}

function Metric({ label, value, warn }) {
  return (
    <div className="px-3 py-2 rounded border border-line bg-wash">
      <div className={`num text-lg font-semibold leading-tight ${warn ? 'text-caution' : 'text-ink'}`}>{value}</div>
      <div className="text-xs text-muted">{label}</div>
    </div>
  );
}

export default function DebateRecord({ verdict }) {
  const m = verdict?.debate_metrics;
  const log = Array.isArray(verdict?.challenge_log) ? verdict.challenge_log : [];
  if (!m) return null;

  const rounds = m.rounds_used || 1;
  const quoteText = m.quotes_checked ? `${m.quotes_verified}/${m.quotes_checked}` : '0';
  const citeText = m.citations_checked ? `${m.citations_matched}/${m.citations_checked}` : '0';
  const tokens = m.tokens_used ? `${(m.tokens_used / 1000).toFixed(1)}k` : '-';
  const rel = Array.isArray(verdict?.quote_checks) ? verdict.quote_checks : [];
  const relTotal = (m.quotes_direct || 0) + (m.quotes_related_only || 0) + (m.quotes_irrelevant || 0);
  const relText = relTotal ? `${m.quotes_direct}/${relTotal}` : '0';

  return (
    <section className="px-5 sm:px-6 py-5 border-b border-line">
      <h3 className="text-sm font-semibold text-muted uppercase tracking-wide">How the panel decided</h3>
      <p className="mt-1 text-sm text-muted max-w-3xl">
        The system picks the challenges from the model outputs (a strong finding in another organ, a possible
        mimic from the same model, a referral flag, a watch-list result, wording the models do not support) and
        computes how likely each alternative is; the Skeptic argues them and may add one of its own. The Moderator
        rules on every challenge. A second round is held only for undecided challenges whose alternative is itself
        a reported model finding (at most 2). A question about the lead diagnosis still open at the end makes the
        case a referral; questions no model or guideline can settle are passed to the clinician.
      </p>

      <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">
        <Metric label={`round${rounds === 1 ? '' : 's'} used (max ${m.max_rounds})`} value={rounds} />
        <Metric label="challenges raised" value={m.challenges_raised} />
        <Metric label="accepted / rejected" value={`${m.accepted} / ${m.rejected}`} />
        <Metric label="unresolved at the end" value={m.unresolved_at_end} warn={m.unresolved_at_end > 0} />
        <Metric label="guideline quotes found in sources" value={quoteText} warn={m.quotes_not_found > 0} />
        <Metric label="quotes that bear on their claim" value={relText}
          warn={(m.quotes_irrelevant || 0) > 0} />
        <Metric label="citations matching a retrieved source" value={citeText}
          warn={m.citations_checked > m.citations_matched} />
      </div>

      {log.length > 0 && (
        <ul className="mt-4 divide-y divide-line border-y border-line">
          {log.map((c) => {
            const [reason, systemNote] = splitReason(c.reason);
            return (
              <li key={c.id} className="py-2.5 grid gap-x-4 gap-y-1 sm:grid-cols-[3rem_1fr_11rem] text-sm">
                <span className="num font-semibold text-muted">{c.id}</span>
                <div>
                  <p>{c.challenge}</p>
                  <p className="text-xs text-faint">
                    {c.type && <span className="font-medium">{TYPE_LABEL[c.type] || c.type}</span>}
                    {c.type && c.source === 'system' && ' · set by the system'}
                    {c.based_on && !c.based_on.toLowerCase().startsWith('none') && ` · based on ${c.based_on}`}
                    {c.likelihood && !c.likelihood.startsWith('n/a') && ` · likelihood vs lead: ${c.likelihood}`}
                  </p>
                  <p className="mt-0.5 text-muted">{reason}</p>
                  {systemNote && <p className="mt-0.5 text-xs text-caution">Rule applied: {systemNote}</p>}
                </div>
                <div className="sm:text-right">
                  <span className={`inline-block px-2 py-0.5 rounded border text-xs font-medium ${RULING_STYLE[c.ruling] || RULING_STYLE.rejected}`}>
                    {rulingLabel(c, rounds)}
                  </span>
                  {c.carried && <p className="mt-1 text-xs text-faint">debated in round 2</p>}
                  {c.about_lead && <p className="mt-0.5 text-xs text-faint">about the lead diagnosis</p>}
                </div>
              </li>
            );
          })}
        </ul>
      )}

      <p className="mt-3 text-xs text-faint">
        {m.quotes_paraphrased > 0 ? `${m.quotes_paraphrased} quote(s) paraphrased rather than word for word · ` : ''}
        {m.quotes_not_found > 0 ? `${m.quotes_not_found} quote(s) not found in any retrieved passage (given no weight) · ` : ''}
        {m.quotes_related_only > 0 ? `${m.quotes_related_only} quote(s) only on the claim's topic (not counted as support) · ` : ''}
        {m.quotes_irrelevant > 0 ? `${m.quotes_irrelevant} off-topic quote(s) (given no weight) · ` : ''}
        {m.llm_calls} model calls, {tokens} tokens
        {m.backup_model_calls > 0 ? `, ${m.backup_model_calls} answered by the backup model` : ''}
        {m.new_challenges_ignored > 0 ? ` · ${m.new_challenges_ignored} new challenge(s) raised after round 1 were ignored` : ''}
        {m.verdict_changed_after_round1 ? ` · verdict changed after round 1 (was: ${m.verdict_after_round1})` : ''}
      </p>

      {rel.length > 0 && (
        <details className="mt-2 text-sm">
          <summary className="cursor-pointer text-xs text-muted">Quote check: does each guideline quote bear on its claim?</summary>
          <ul className="mt-2 space-y-1.5">
            {rel.map((d, i) => (
              <li key={i} className="text-xs">
                <span className={`font-medium ${RELEVANCE_STYLE[d.label] || ''}`}>{RELEVANCE_LABEL[d.label] || d.label}</span>
                <span className="text-muted">: "{d.quote}"</span>
                <span className="text-faint"> for the claim "{d.claim}"</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
