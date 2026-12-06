import Markdown from './Markdown';

const ROLES = {
  advocate: { name: 'Advocate', role: 'proposes the most likely diagnosis' },
  skeptic: { name: 'Skeptic', role: 'argues for alternatives and checks for over-reach' },
  evidence: { name: 'Evidence check', role: 'compares claims with the retrieved guideline passages' },
  moderator: { name: 'Moderator', role: 'open question for the next round' },
};

/** Splits "Role: text" turns and numbers the rounds (a round starts with the Advocate). */
function parseTurns(transcript) {
  let round = 0;
  return transcript.map((raw, i) => {
    const m = raw.match(/^(Advocate|Skeptic|Evidence[- ]?Checker|Moderator[^:]*)\s*:\s*/i);
    const label = m ? m[1].toLowerCase() : 'moderator';
    const kind = label.startsWith('advocate') ? 'advocate'
      : label.startsWith('skeptic') ? 'skeptic'
      : label.startsWith('evidence') ? 'evidence' : 'moderator';
    if (kind === 'advocate') round += 1;
    return { i, kind, round: Math.max(round, 1), text: m ? raw.slice(m[0].length) : raw };
  });
}

/**
 * "[SOURCE, location]:\ntext" blocks from the RAG context (location is "p. N", "section: X" or, for the
 * older index, "Page N"). Lines like "[ECG]: No guideline passage ..." mark modalities with no relevant text.
 */
function parsePassages(context) {
  if (!context) return [];
  const parts = context.split(/\[([^\]\n]+)\]:\n/);
  // split() with one capture group gives [before, source, text, source, text, ...]
  const out = [];
  for (let k = 1; k < parts.length; k += 2) {
    const text = (parts[k + 1] || '').split(/\n\n\[[A-Z]+\]: No guideline passage/)[0].trim();
    out.push({ source: parts[k].replace(/(Page \d+)\.0$/, '$1'), text });
  }
  return out;
}

/** Modalities for which the search found nothing relevant enough. */
function parseNoMatch(context) {
  return [...(context || '').matchAll(/\[([A-Z]+)\]: No guideline passage/g)].map((m) => m[1]);
}

export default function Discussion({ transcript = [], retrievedContext = '' }) {
  if (!transcript.length) return null;
  const turns = parseTurns(transcript);
  const rounds = turns.reduce((n, t) => Math.max(n, t.round), 1);
  const passages = parsePassages(retrievedContext);
  const noMatch = parseNoMatch(retrievedContext);
  // The backend marks a failed guideline search with this prefix (multi_agent/rag_config.py)
  const retrievalFailed = retrievedContext.startsWith('GUIDELINE_RETRIEVAL_UNAVAILABLE');
  const noPassages = !retrievalFailed && !passages.length;

  return (
    <section className="px-5 sm:px-6 py-5 border-b border-line">
      <details>
        <summary className="cursor-pointer select-none">
          <span className="text-sm font-semibold text-muted uppercase tracking-wide">Panel discussion</span>
          <span className="ml-2 text-sm text-muted">
            {turns.length} contributions over {rounds} {rounds === 1 ? 'round' : 'rounds'}
          </span>
          {(retrievalFailed || noPassages) && (
            <span className="ml-2 text-sm text-caution">· no guideline passages retrieved</span>
          )}
        </summary>

        {retrievalFailed && (
          <p className="mt-3 text-sm text-caution max-w-3xl">
            Guideline retrieval was unavailable for this case, so the evidence check used general clinical
            knowledge only and cites no guideline documents.
          </p>
        )}
        {!retrievalFailed && noMatch.length > 0 && (
          <p className="mt-3 text-sm text-caution max-w-3xl">
            No sufficiently relevant guideline passage was found for: {noMatch.join(', ')}. Claims about
            {noMatch.length === 1 ? ' this test' : ' these tests'} were judged without guideline text.
          </p>
        )}

        <p className="mt-3 text-sm text-muted max-w-3xl">
          Four language-model agents review the model outputs. They see probabilities only, not the images,
          and cannot add findings the models did not report.
        </p>

        <ol className="mt-4 space-y-5">
          {turns.map((t, idx) => {
            const r = ROLES[t.kind];
            const newRound = idx === 0 || turns[idx - 1].round !== t.round;
            return (
              <li key={t.i}>
                {newRound && rounds > 1 && (
                  <div className="mb-3 text-xs font-semibold text-faint uppercase tracking-wide">Round {t.round}</div>
                )}
                <div className="pl-4 border-l-2 border-line">
                  <div className="text-sm">
                    <span className="font-semibold">{r.name}</span>
                    <span className="text-muted"> — {r.role}</span>
                  </div>
                  <div className="mt-1.5">
                    <Markdown>{t.text}</Markdown>
                  </div>
                </div>
              </li>
            );
          })}
        </ol>

        {passages.length > 0 && (
          <details className="mt-6">
            <summary className="cursor-pointer select-none text-sm font-semibold">
              Guideline passages retrieved ({passages.length})
            </summary>
            <ul className="mt-3 space-y-3">
              {passages.map((p, i) => (
                <li key={i} className="text-sm">
                  <div className="text-muted">{p.source}</div>
                  <p className="mt-1 text-ink/80 bg-wash border border-line rounded px-3 py-2 whitespace-pre-line">{p.text}</p>
                </li>
              ))}
            </ul>
            <p className="mt-2 text-xs text-faint">
              Retrieved from the guideline knowledge base (clinical guidelines and reference texts). Passages explain
              what a finding means and how it is confirmed; they do not confirm what is in the image.
            </p>
          </details>
        )}
      </details>
    </section>
  );
}
