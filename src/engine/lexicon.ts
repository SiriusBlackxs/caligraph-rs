// Italian & English lexicon with bigram beam search word decoder.

import type { OfflineGlyphGuess } from './glyphs';

const RAW_WORDS = [
  'a ad ai al alla alle allo agli all anche ancora andare anno anni acqua adesso altro altra altri altre',
  'amore appunti aria arte attenzione attesa attuale aura avere azione',
  'basso bella bello bene beni bianco bisogni bisogno buona buono buon bravo brava buongiorno buonasera',
  'cadere caldo cambiare camera cammino campo cane cani capire capo carico caro carta casa casi caso causa',
  'cercare certo che chi chiaro chiede chiedere chiesa cielo cinque citta città classe chiave cima circa',
  'cioè ci col come cominciare compito comprare comune con conoscere considerare conta conto contro corpo',
  'correre cosa cose così costa costo crescere cui cuore cura',
  'da dal dalla dalle dallo dagli dare data dato davanti decidere dentro destra detto deve devo di',
  'dice dicendo dietro dieci differenza difficile difficoltà dire diretto diritto diverso diviso dolce',
  'domanda domani donna donne dopo dormire dove dovere due dunque durante',
  'e ecc ecco ed effetto elemento esempio esercizi esercizio essere est estate età',
  'fa faccia facile fatto fare farsi fase favore febbraio festa figura file filo finale fine fino',
  'fisica fiore fiori fondo forma forte fortuna forza fra frase frasi freddo fresco fronte frutto fuori',
  'gamba gatto gente gesto gettare già giù giallo gioco giorno giorni giovane girare giusto gloria',
  'grado grande grandi grasso grave grazie grigio gruppo guarda guardare guida gusto',
  'ha hai hanno ho',
  'idea idee ieri il immagine importante impossibile in infatti inizio insieme intorno inverno io',
  'la là largo lasciare lato lavoro leggere legge leggero lei lento lettera lettere letto leva',
  'li lì libero libri libro limite linea linee lingua lista lontano loro luce lui luglio luna lungo luogo',
  'ma madre maggio maggiore mai male mamma mangiare mano mani mantenere mare marzo massa materia',
  'mattina media medio meglio meno mente mentre mercato merito mese mesi messa messo',
  'metà metodo mettere mezzo mi mia mie miei mio misura mobile moda modello modo molto molti molta molte',
  'momento mondo monte monti morire mostrare moto motivo muovere musica',
  'nascere natura naturale nave ne né neanche vicino nessuna nessuno niente no noi nome nomi',
  'non nord normale nostro nostra nostri nostre nota note notte nove nuovo nuova nuovi nuove numero numeri',
  'o oppure occhio occhi occorre odiare oggi ogni ognuno olio oltre ombra onda opera opposto ora',
  'ordine orecchio oro ormai orologio osservare ottenere otto ovest',
  'padre paese pagina pagine paio palazzo palla pane panno parco parlare parola parole parte parti',
  'partire passato passo pasta patria paura pausa pazienza pezzo pezzetto piacere piano pianeta',
  'pianta piazza piccolo piccola piccoli piccole piede piedi pieno pietra pigliare pioggia più piuttosto',
  'poco pochi poca poche poi poichè poiché politica polso ponte popolo porta portare porto posa',
  'posizione posso posta posto potere povero pranzo pratica preciso preferire prego prendere',
  'preparare presente presto prezzo prima primo programma pronto proprio prova provare pubblico',
  'pulire punto punti pure puro',
  'qua quaderno quale quali qualche quando quanto quasi quattro quel quella quelle quelli quello',
  'questi questo questa queste qui quindi',
  'raccogliere racconto radio ragazza ragazzo ragione rapido rapporto reale regola resto rete',
  'riuscire ricchezza ricevere ricordare ridere riempire riguardare rimanere rimasto riprendere',
  'risposta rispondere risultato ritardo ritorno ritrovare riva rosso roba roma rosa rotondo rubare',
  'ruota',
  'sa sai sanno sapere sala sale salire salto sangue sano santo scarpa scatola scegliere scendere',
  'scienza scienze scolaro scopo scrivere scritto scuola scusa scusare se sé secondo seconda sede',
  'sedere segnare segno seguire sembra sembrare semplice sempre senso sentire senza sera serie',
  'serio servo sette settimana settimo sforzo sguardo si sì sia siamo siano sicuro',
  'signore silenzio simile sistema situazione so solo sola soli sole soltanto somma',
  'sonno sono sopra soprattutto sorella sorgere sorridere sorte sosta sotto spesso spesa',
  'spiegare spingere spirito sport sposa squadra stabilire stagione stanza stare stato',
  'stazione stella stesse stesso stessa stima storia storie strada strano stretto studio',
  'studiare su subito successo sud suonare suono superare sveglia sviluppo',
  'tabella tagliare tale tanti tanto tardi tasca tavolo tazza teatro tema tempo tendere tenere',
  'tentare termine terra terzo testa testo tetto ti tipo tirare titolo toccare togliere',
  'tornare torre torta torto totale tra traccia tranquillo trasformare trattare tre',
  'treno trenta triste troppo trovare tu tua tue tuo tuoi tutti tutto tutta tutte',
  'uccello udire uguale ultimo ultima ultimi ultime umano umido un una uno unica unico unità',
  'università uomo uomini uovo usare uso utile uscire uscita',
  'va vai valle valore vano vapore vario vasca vecchio vede vedere vedi vela veloce vendere',
  'venerdì venire vento venti vera vero verde verità verso vestire vetro via viaggiare viaggio',
  'vicino video viene vieni vigilia villa vincere vino viola virtù viso vista visto vita',
  'vivere vivo voglia voglio voi volante volare volere volta volte vostro vostra vostri vostre',
  'voto vuoto zero zona zucchero zio',
  'ciao ecco perche perché cioe cioè gia già piu più puo può cosi così finche finché poiche poiché',
  'hello world test note notes text word words work time good read write math graph chart table code',
].join(' ');

const LEXICON_SET = new Set(RAW_WORDS.split(/\s+/));

const HIGH_FREQ_BIGRAMS = new Set([
  'la','le','li','lo','al','el','il','ol','ul',
  'ra','re','ri','ro','ru','ar','er','ir','or','ur',
  'ta','te','ti','to','tu','at','et','it','ot','ut',
  'na','ne','ni','no','nu','an','en','in','on','un',
  'ca','ce','ci','co','cu','ch','ac','ec','ic','oc',
  'ma','me','mi','mo','mu','am','em','im','om','um',
  'pa','pe','pi','po','pu','ap','ep','ip','op','pr',
  'sa','se','si','so','su','as','es','is','os','us','st','sc','sp',
  'da','de','di','do','du','ad','ed','id','od',
  'va','ve','vi','vo','av','ev','iv','ov',
  'fa','fe','fi','fo','fu','fr',
  'ga','ge','gi','go','gu','gh','gl','gn',
  'ba','be','bi','bo','bu','br',
  'za','ze','zi','zo','zz',
  'qu','ua','ue','ui','uo','ia','ie','io','iu','ai','ei','oi','au','eu',
  'tr','cr','gr','dr','pl','tt','ss','ll','mm','nn','pp','rr','cc','bb','gg',
  'th','he','nd','ou','wo','rl','ld','oo','ee','ea',
]);

const AWKWARD_BIGRAMS = new Set([
  'qx','qz','jq','jx','jz','vx','zx','xz','pq','qp','bq','qb','kq','qk',
  'wx','xw','wv','vw','cx','xc','mx','xm','nx','xn','tx','xt',
]);

export function decodeWordFromCandidates(
  slotCandidates: OfflineGlyphGuess[][],
  rawBest: string[],
): string[] {
  const n = slotCandidates.length;
  if (n < 2 || n > 16) return [...rawBest];

  const hasSymbol = rawBest.some((c) => /[0-9=+\-*/()∫?!]/.test(c));
  if (hasSymbol) return [...rawBest];

  const pruned: Array<Array<[string, number]>> = [];
  for (let idx = 0; idx < n; idx++) {
    const cands = slotCandidates[idx];
    const fb = rawBest[idx] ?? '?';
    if (cands.length === 0) {
      pruned.push([[fb, 0.22]]);
      continue;
    }
    const topScore = cands[0].score;
    const kept: Array<[string, number]> = cands
      .filter((c) => c.score <= topScore + 0.115 && c.score <= 0.305)
      .slice(0, 4)
      .map((c) => [c.glyph, c.score]);
    if (kept.length === 0) kept.push([cands[0].glyph, cands[0].score]);
    pruned.push(kept);
  }

  interface BeamPath {
    glyphs: string[];
    cost: number;
  }

  let beam: BeamPath[] = pruned[0].map(([ch, score]) => ({
    glyphs: [ch],
    cost: score,
  }));

  for (let s = 1; s < pruned.length; s++) {
    const slot = pruned[s];
    const nextBeam: BeamPath[] = [];
    for (const path of beam) {
      const prev = path.glyphs[path.glyphs.length - 1] ?? ' ';
      const prevL = prev.toLowerCase();
      for (const [ch, score] of slot) {
        const curL = ch.toLowerCase();
        const bg = prevL + curL;
        let stepCost = score;
        if (HIGH_FREQ_BIGRAMS.has(bg)) stepCost -= 0.014;
        else if (AWKWARD_BIGRAMS.has(bg)) stepCost += 0.038;
        if (/[a-zàèéìòù]/.test(prev) && /[A-Z]/.test(ch)) stepCost += 0.032;
        nextBeam.push({
          glyphs: [...path.glyphs, ch],
          cost: path.cost + stepCost,
        });
      }
    }
    nextBeam.sort((a, b) => a.cost - b.cost);
    beam = nextBeam.slice(0, 24);
  }

  let bestGlyphs = [...rawBest];
  let bestFinal = Infinity;
  for (const path of beam) {
    const wordLower = path.glyphs.join('').toLowerCase();
    let finalCost = path.cost;
    if (LEXICON_SET.has(wordLower)) {
      finalCost -= wordLower.length >= 4 ? 0.088 : 0.056;
    }
    const hasLower = path.glyphs.some((g) => /[a-zàèéìòù]/.test(g));
    const midCaps = path.glyphs.slice(1).filter((g) => /[A-Z]/.test(g)).length;
    if (hasLower && midCaps > 0) finalCost += midCaps * 0.045;
    if (finalCost < bestFinal) {
      bestFinal = finalCost;
      bestGlyphs = path.glyphs;
    }
  }

  return bestGlyphs;
}
