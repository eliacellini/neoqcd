# Fermioni dinamici in neoqcd: piano (branch `fermions`)

> **Archived plan (12 December 2026).** Superseded by `doc/fermions.md` (what the code does, with
> its results) and `TODO_fermions.md` (what is open). Kept as the history of the work, in Italian;
> its statements are not updated and some are out of date.

**Punti aperti: l'elenco unico e aggiornato è `TODO_fermions.md`** (dal 6 dicembre 2026). Questo file resta la cronologia delle sessioni; gli "Aperto" in fondo alle sezioni sono quelli di allora.

Stato: piano del 4 novembre 2026; prima implementazione completata nella notte del 6-7 novembre 2026 (vedi "Stato al 7 novembre" in fondo e `doc/fermions.md`).

## Decisioni prese

- **Difetto solo nel settore di gauge** (Bonanno, Clemente, D'Elia, Maio, Parente, arXiv:2404.14151, "Full QCD with milder topological freezing"). Il fattore c(r) sui link che attraversano il difetto entra solo in S_YM; il determinante fermionico non partecipa al tempering. La differenza d'azione dello swap resta puramente di gauge e locale (contributo nullo oltre 2 passi reticolari dal difetto). Gli autori scrivono che il setup "can be applied verbatim" a Wilson. Lo scheletro di scambio in `distributedPT.py` resta quindi invariato.
- **Prima Wilson, poi staggered.** Wilson con N_f = 2: det(D†D) è esattamente due sapori degeneri, niente rooting, niente RHMC. Staggered: N_f = 4 con HMC esatto come primo passo, N_f = 2 con RHMC (approssimazione di Zolotarev per (M†M)^(-1/2), multishift CG) come secondo.
- **Niente clover all'inizio.** Si aggiunge dopo come termine di forza separato; i benchmark di letteratura scelti sono tutti a c_sw = 0.
- **Obiettivi di questo piano: SNF e parallel tempering (REX) con fermioni.** O-REX e NEO-REX con fermioni sono rimandati a un piano successivo, che partirà da questi due. Ordine: Dirac + solver → HMC → NE-MCMC → SNF; REX in parallelo dopo l'HMC; DD-HMC in parallelo come blocco locale, non prerequisito.
- **Protocollo libero.** Il flusso e il NE-MCMC devono accettare come parametro del protocollo β, κ o il difetto (bc), con la stessa interfaccia; la scelta è a runtime, come oggi `protocol_type` in `Flow`. Il costo per passo cambia (vedi fase 4) ma il codice è uno solo.
- **Condizioni al bordo fermioniche:** periodiche nello spazio, antiperiodiche nel tempo (convenzione di tutti i benchmark sotto). Il difetto non le tocca.
- Tutto in PyTorch, stesso layout dei tensori di gauge (B, D, reticolo, N, N). Campi fermionici: (B, reticolo, 4, N) complessi.
- Test unitari sul Mac; ogni run su Leonardo (debug per test e pilota, produzione per benchmark lunghi).

## Principio di validazione

Ogni blocco ha tre livelli di controllo, in quest'ordine:

1. **Esatto su 4^4 e 8^4.** La matrice di Wilson-Dirac su 4^4 ha dimensione 4^4 x 12 = 3072 (staggered: 768) e il determinante denso si calcola in frazioni di secondo; su 8^4 con even-odd è 24576 x 24576 e si calcola su A100 in secondi. Questo rende esatti: il controllo di det e di log det ratio, un Metropolis con determinante esatto come algoritmo indipendente da confrontare con l'HMC, e la verifica dei rapporti di partizione per Jarzynski.
2. **Identità interne.** Reversibilità, <exp(-ΔH)> = 1, forza contro differenze finite, γ5-hermiticità, teoria libera analitica.
3. **Codice indipendente su 4^4 e 8^4** (benchmark principale a volume piccolo, deciso il 4/11): openQCD per Wilson (c_sw = 0, bc_type 3 periodiche, fermioni antiperiodici nel tempo), Grid per staggered naive e come seconda opinione su Wilson. Noi scegliamo i punti: i due MIT su 8^4 (β = 5.6, κ = 0.153 e 0.1545) più un quark più leggero per stressare il solver. Su 8^4 un run da 1000 traiettorie in openQCD è questione di minuti e dà <P> a ~1e-4. Da verificare in un job di debug: build su Leonardo, e se openQCD accetta 4^4 (ha vincoli sui blocchi locali; Grid non ha problemi a 4^4).
4. **Letteratura** (tabella sotto) come verifica finale, un solo punto a volume medio.

## Benchmark di letteratura

### Wilson N_f = 2, azione di gauge di Wilson, c_sw = 0

| Reticolo | β | κ | <P> | am_PCAC | am_π | Fonte |
|---|---|---|---|---|---|---|
| 4^4 | 1.0 | 0.1 | solo istogrammi (HMC chroma: τ = 0.5, 5 passi leapfrog, acc. ~95%, 65k conf.) | | | Abbott et al., PoS LATTICE2022 036, arXiv:2208.03832 |
| 8^4 | 5.6 | 0.1530 e 0.1545 | solo figure normalizzate (9k conf. HMC con pseudofermioni; pesi con determinante esatto su 8^4) | | | Abbott et al., PRD 109 (2024) 094514, arXiv:2401.10874, Model C |
| 2D SU(3), 16^2 | 6.0 | 0.265 | solo istogrammi (3200 conf. HMC) | | | Abbott et al., arXiv:2207.08945, Sez. IV B |
| 12^3 x 24 | 5.6 | 0.156 | 0.56991(2) (24540 traiettorie); run brevi 0.56982(7), 0.56991(6), 0.56995(4) | | | Hasenbusch, arXiv:1805.03560, Tab. I e testo |
| 32 x 16^3 | 5.6 | 0.15750 | 0.57255(6) | 0.0279(4) | 0.298(5) | Lüscher, CPC 165 (2005) 199, hep-lat/0409106, Tab. 3 |
| 32 x 16^3 | 5.6 | 0.15800 | 0.57335(4) | 0.0153(4) | 0.242(4) | idem |
| 32 x 16^3 | 5.6 | 0.15825 | 0.57387(5) | 0.0092(4) | 0.209(7) | idem |
| 32 x 24^3 | 5.6 | 0.15750 | 0.57250(4) | 0.0273(4) | 0.280(3) | idem |
| 32 x 24^3 | 5.6 | 0.15800 | 0.57344(3) | 0.0143(3) | 0.188(5) | idem |
| 32 x 24^3 | 5.6 | 0.15825 | 0.57383(2) | 0.0084(4) | 0.153(4) | idem |
| 24^3 x 32 | 5.6 | 0.15750 / 0.15800 / 0.15825 | 0.57250(3) / 0.57339(3) / 0.57384(4) | | | Urbach, Jansen, Shindler, Wenger, hep-lat/0506011, Tab. 3 |

Note:
- I lavori MIT fissano i punti a volume piccolo con Wilson N_f = 2 non migliorato (4^4 a β = 1, κ = 0.1; 8^4 a β = 5.6, κ = 0.153 e 0.1545; 2D SU(3) su 16^2) ma non pubblicano valori numerici: le figure sono istogrammi normalizzati all'HMC o derivate normalizzate al flusso. Servono come scelta dei parametri, non come numeri. Il 2D SU(3) gira nel codice così com'è (D parametrico).
- Il determinante esatto arriva fino a 8^4: con even-odd la matrice è 24576 x 24576 complessa (9.6 GB in fp64), LU su A100 in secondi; senza even-odd 49152 x 49152 (38 GB), ancora fattibile. Abbott et al. 2024 usano proprio il determinante esatto su 8^4. Quindi il Metropolis a determinante esatto e i rapporti di partizione esatti valgono anche a 8^4, nei punti β = 5.6, κ = 0.153 e 0.1545.
- Il punto 4^4 a β = 1, κ = 0.1 è a coupling forte e quark pesante: è il caso in cui l'HMC in PyTorch gira in minuti e il determinante esatto chiude il cerchio. Non ci sono numeri nel testo, solo figure; il nostro riferimento è il Metropolis a determinante esatto.
- Il punto 12^3 x 24, κ = 0.156 è l'unico benchmark di letteratura fattibile: quark pesante (m_PS ≈ 0.90 GeV, a ≈ 0.098 fm da Orth, Lippert, Schilling, hep-lat/0503016), τ_int(P) ≈ 13 traiettorie. Circa 1000 traiettorie bastano per un errore di ~1e-4 su P: stima ~1 giorno di A100, da fare una sola volta in coda di produzione come verifica finale.
- I punti 32 x 16^3 e 32 x 24^3 sono riportati solo come riferimento: Lüscher usò 8000 traiettorie con τ_int(P) ≈ 50-70; in PyTorch sono settimane di GPU. Non sono benchmark per noi.
- Il motivo per cui la letteratura non ha tabelle a 4^4 o 8^4 per Wilson N_f = 2 puro è che nessuno le pubblica. Il benchmark a volume piccolo lo costruiamo noi: determinante esatto su 4^4 e openQCD su 8^4 (c_sw = 0, bc periodiche, minuti di run).
- Punto aggiuntivo economico, SU(2) N_f = 2 Wilson: 12^4, β = 2.12, κ = 0.15, <P> = 0.5777(3) con HMC (Jansen, Liu, hep-lat/9506020; valore dal riassunto della ricerca bibliografica, da verificare nel paper). Il codice è SU(N) con N parametrico; a due colori (8 componenti per sito, matrici 2 x 2) un 12^4 costa qualche volta un 8^4 a tre colori, ordine di ore. Controllo opzionale: gradino tra il 4^4 esatto e il 12^3 x 24.

Stime d'ordine di grandezza per l'HMC Wilson in PyTorch su A100, fp64 (da misurare in fase 1):

| Reticolo | κ | Siti | Solve | Traiettoria | Traiettorie per δP ~ 1e-4 | Totale |
|---|---|---|---|---|---|---|
| 4^4 | 0.1 | 256 | ms | secondi | centinaia | minuti |
| 8^4 | ~0.15 | 4k | ~0.1 s | ~10 s | ~1000 | ore |
| 12^3 x 24 | 0.156 | 41k | ~0.5-1 s | ~1 min | ~1000 | ~1 giorno |
| 32 x 16^3 | 0.1575 | 131k | ~3-6 s | ~5 min | ~8000 | settimane |

### DD-HMC (Lüscher 2005, stessa tabella)

Parametri di Tab. 1: blocchi 8^4 su 32 x 16^3, blocchi 8 x 6^2 x 12 su 32 x 24^3, accettanza 0.71-0.90. Link attivi: entrambi gli estremi nel blocco e al più uno sul bordo interno (Fig. 2). Traslazione casuale del campo a ogni ciclo (eq. 3.9): il codice ha già la traslazione periodica (commit b30ce34). Fattorizzazione eq. (3.5): det D = det D_Ω det D_Ω* det{1 - D_Ω^-1 D_∂Ω D_Ω*^-1 D_∂Ω*}; il complemento di Schur agisce solo sui campi su ∂Ω*.

### Staggered

Nessuna tabella pulita a volume piccolo con azione staggered non migliorata trovata. Quello che c'è:
- Kennedy, "Algorithms for dynamical fermions", hep-lat/0607038: RHMC N_f = 2+1 staggered naive su 8^3 x 4, m_s = 0.25, azione di Wilson; cumulante di Binder di <ψ̄ψ> in Tab. 1, plaquette solo in figura (Fig. 5).
- Clark, "Algorithm shootout: R versus RHMC", hep-lat/0510004; Clark, Joó, Kennedy, hep-lat/0209035: confronti R vs RHMC con plaquette, da estrarre.
- Test MILC `ks_imp_rhmc/test`: input 6^4, β = 6.5, masse 0.01/0.05, ma azioni migliorate (asqtad/HISQ) e output di run corti: utili come controllo di regressione del codice MILC, non come riferimento fisico.

Strategia: per staggered il riferimento è (a) il determinante esatto su 4^4 e 8^4 e (b) un run nostro di Grid (NaiveStaggeredFermion, HMC per N_f = 4 e RHMC per N_f = 2) su 4^4 e 8^4 a due o tre valori di (β, m). MILC come alternativa se Grid non si costruisce su Leonardo.

Checklist di convenzioni da allineare prima di confrontare con un codice esterno: definizione di κ (1/(2 m0 + 8)) e di m per staggered, fasi staggered, bc fermioniche nel tempo, normalizzazione della plaquette stampata (openQCD e Grid usano normalizzazioni diverse), lunghezza di traiettoria e definizione di τ_int, segno e normalizzazione di Q.

### Modello di Schwinger (opzionale, banco di prova 2D a determinante esatto)

- Albergo et al., arXiv:2202.11712: N_f = 2 Wilson, β = 2.0, κ = 0.276, L = 16. Baseline con HMC aumentato (1.2 x 10^7 configurazioni): <ψ̄ψ> = 1.50918(9), χ_Q = 0.003875(4). HMC a determinante esatto, τ = 1, 10 passi, acc. 94%.
- Finkenrath, arXiv:2201.02216, Tab. I (N_f = 2 Wilson, verificare L nel testo prima dell'uso): β = 3.0, m0 = -0.082626, am_PS = 0.2241(38), P = 0.82705(12); β = 6.0, m0 = -0.034249, am_PS = 0.1649(23), P = 0.91659(10); β = 8.45, m0 = 0, am_PS = 0.1951(17), P = 0.94084(7). Stesso paper: decomposizione a domini del determinante via Schur ricorsivo con accept/reject gerarchico, cioè la versione 2D di ciò che vogliamo in NEO-REX.
- Richiede un modulo U(1) separato (il codice è SU(N)). Da fare solo se NE-MCMC/SNF con fermioni danno problemi che vogliamo isolare a costo zero.

### NE-MCMC e SNF con fermioni

Non trovato nessun lavoro con Jarzynski e pseudofermioni in 4D. Caselle, Nada, Panero (arXiv:1801.03110) discutono l'estensione a QCD solo nel testo. Le referenze per i flussi con pseudofermioni sono Abbott et al., arXiv:2207.08945 (2D U(1) e SU(3), N_f = 2) e arXiv:2208.03832 (4^4). Questa parte è nuova: i benchmark sono le identità esatte su 4^4.

## Fasi

### Fase 0: operatore di Dirac e solver

Modulo `src/neoqcd/fermions/dirac.py`, `solver.py`.
- D = 1 - κ H nella convenzione di Hasenbusch (κ = 1/(2 m0 + 8)), matrici γ euclidee esplicite nel file con test di anticommutazione.
- Precondizionamento even-odd: D_ee - κ^2 H_eo H_oe. Operatore γ5 D hermitiano; CG su D†D e BiCGstab su D.
- Operatore staggered con fasi η_μ(x), stesso modulo.
- Test: (1) D denso su 4^4 e 2^3 x 4 costruito per colonne e confrontato con l'applicazione sparsa; (2) γ5-hermiticità; (3) teoria libera: correlatore pionico analitico su reticolo finito; (4) log det esatto vs tr log via precondizionamento even-odd; (5) solver: residuo e simmetria.

### Fase 1: pseudofermioni e HMC

Modulo `pseudofermion.py`, `hmc.py`.
- Azione S_pf = φ† (D†D)^-1 φ (even-odd), refresh φ = D† η.
- Forza: derivata di S_pf rispetto ai link, con la proiezione su su(3) già in `sun_utils`. Test contro differenze finite dell'azione, per link.
- Integratori leapfrog e Omelyan, due scale temporali (gauge/fermione), mass preconditioning di Hasenbusch (hep-lat/0107019) come opzione.
- Test: reversibilità (|ΔH| andata-ritorno a precisione macchina), <exp(-ΔH)> = 1, scala ΔH ∝ δτ^2, confronto con Metropolis a determinante esatto su 4^4 (plaquette, Polyakov, correlatore pionico).
- Benchmark: 4^4 (β = 1, κ = 0.1) e 8^4 (β = 5.6, κ = 0.153 e 0.1545, i punti MIT) con determinante esatto; 8^4 contro openQCD; SU(2) 12^4 (Jansen, Liu, opzionale); infine 12^3 x 24 β = 5.6, κ = 0.156 una sola volta.
- Misura del costo per solve e per traiettoria su A100 (fp64) a 8^4, 12^3 x 24, 16^3 x 32: decide il resto del piano.

### Fase 2 (traccia E, opzionale e parallela): DD-HMC

Modulo `ddhmc.py`.
- Blocchi, link attivi, fattorizzazione (3.5), pseudofermioni di blocco con bc di Dirichlet e pseudofermione del complemento di Schur.
- Test: la fattorizzazione con matrici dense su 4^4 con blocchi 2^4; stesse medie dell'HMC pieno su 4^4 e 8^4.
- Collegamento con il difetto: il blocco attivo coincide con la regione del difetto più il suo alone, così il lavoro di non equilibrio nelle fasi 3-6 ha la parte di blocco locale e solo il complemento di Schur non locale.

### Fase 3: NE-MCMC (primo passo della fase 4)

- Protocollo in β o in κ (da fissare; con il trucco di Bonanno un protocollo in bc ha lavoro puramente di gauge e i fermioni entrano solo nei passi stocastici).
- Lavoro: ΔS_g + ΔS_pf a φ fisso tra passi consecutivi; refresh di φ dentro il passo di equilibrio. L'identità di Jarzynski vale sulla distribuzione congiunta (U, φ).
- Test esatto: su 4^4 il rapporto Z(κ_2)/Z(κ_1) si confronta con la media di det ratio esatti su un campione di equilibrio; <exp(-W)> deve coincidere entro errori.

### Fase 4: SNF con fermioni (obiettivo 1)

Punto di partenza nel codice: `Flow` in `flow.py` con `flow_type='nemcmc'`/`'snf'` e `protocol_type='beta'` o `'bc'`, strati stout/residual tra blocchi stocastici che oggi sono sweep di heatbath e overrelaxation (`NEMCMC_update`); driver `main/main_nemcmc_snf.py` con `--protocol-file`; training in `cnf_training.py`.

**Cosa cambia con i fermioni**
- *Blocco stocastico:* una o più traiettorie HMC al valore corrente del parametro, con refresh degli pseudofermioni all'inizio del blocco. In alternativa DD-HMC sulla regione attiva, quando la fase 2 è pronta (non è un prerequisito).
- *Lavoro:* a campi fissi tra un passo del protocollo e il successivo, ΔS = ΔS_g + ΔS_pf; per uno strato deterministico U → U'(U), ΔS = S(U') − S(U) − log det J, con S che include S_pf a φ fisso. L'identità di Jarzynski vale sulla distribuzione congiunta (U, φ), perché il refresh di φ è un passo di equilibrio esatto.
- *Gradiente per il training:* dS_pf/dU è la forza fermionica. Lo stesso solve X = (D†D)^-1 φ dà il valore di S_pf e il suo gradiente: funzione autograd custom, un solve per strato deterministico, nessuna retropropagazione attraverso il CG. La loss resta quella attuale (lavoro, KL, path gradient).
- *Niente flusso condizionale sugli pseudofermioni:* nei flussi di Abbott et al. serve un modello condizionale per φ perché φ è campionato una volta sola; nell'SNF φ viene ricampionato in ogni blocco stocastico, quindi basta il modello marginale sui link. È un argomento a favore dell'SNF da misurare, non da assumere.

**Tre protocolli, una interfaccia.** L'azione S(U, φ; λ) espone `action(x, parameter)` e `action_difference(x, p_old, p_new)` per λ ∈ {β, κ, bc}, come oggi per bc in `mcmc.py`; `Flow` sceglie con `protocol_type`. Cosa costa ogni passo a campi fissi:
- *β, κ fisso*: S_pf non dipende da β, il lavoro stocastico è Δβ S_g, zero solve fuori dall'HMC e dagli strati deterministici. Il più economico, primo da far girare.
- *κ, β fisso*: ΔS_pf = φ†[(D†D)^-1(κ_new) − (D†D)^-1(κ_old)]φ, due solve per passo (uno se si tiene la soluzione del passo precedente). Confronto diretto con il Model C di Abbott et al. (κ 0.153 → 0.1545 su 8^4).
- *bc (difetto)*: con il difetto solo di gauge il lavoro è puramente di gauge e locale, come oggi; i fermioni entrano solo nei blocchi HMC. È il protocollo che condivide tutto con il REX della fase 5.
- *β lungo una linea di fisica costante*: β e κ insieme, due solve per passo; estensione dei due casi sopra, non un caso a parte.

**Passi**
1. Blocco stocastico HMC dentro `Flow` al posto di `NEMCMC_update`, con protocollo in β e senza strati deterministici: è NE-MCMC con fermioni (fase 3) ed è il primo deliverable.
2. Strati deterministici con S_pf nel lavoro e autograd della forza. Test: gradiente della loss contro differenze finite su 4^4; lavoro medio e identità di Jarzynski contro i rapporti di partizione esatti (det denso) su 4^4 e 8^4.
3. Training su 4^4 e 8^4 nei punti di benchmark, nei tre protocolli, tutti con il punto finale su un benchmark verificabile:
   - *β a κ fisso:* β 5.45 → 5.6 a κ = 0.153 (arrivo sul punto MIT 8^4) e a κ = 0.156 (arrivo sul 12^3 x 24 di Hasenbusch). L'intervallo è scelto per analogia con i protocolli di pura gauge di arXiv:2412.00200 (a2: 5.896 → 6.037, a3: 6.02 → 6.178, b0: 6.0 → 6.2), che riducono a di circa il 22%; con N_f = 2 la funzione β è simile in grandezza, quindi Δβ ≈ 0.15. Il rapporto a(β0)/a(βt) va misurato con t0 sui nostri ensemble, perché a κ fisso cambia anche la massa del quark: è un protocollo algoritmico, non a fisica costante.
   - *κ a β fisso:* κ 0.153 → 0.1545 a β = 5.6 (partenza dal punto MIT 8^4, Model C di Abbott et al.).
   - *bc:* 1 → 0 sul difetto, nei punti dell'SNF pure gauge della fase 5. Confronto con HMC puro: ESS, accettanza, osservabili. Confronto con i numeri di Abbott et al. (ESS 48% su 8^4 per il flusso puro nel protocollo in κ) a parità di punto.
4. Costo: solve per configurazione prodotta, contro HMC e contro flusso puro, nel metodo già usato per il paper SNF.

**Benchmark esatti:** su 4^4 e 8^4 ogni quantità dell'SNF è verificabile con il determinante denso: la media di exp(−W) contro Z_1/Z_0 esatto, e l'ESS contro i pesi esatti.

### Fase 5: REX con difetto di gauge (obiettivo 2, in parallelo alle fasi 3 e 4)

- Repliche aggiornate con HMC (o DD-HMC), swap con la differenza d'azione locale già implementata.
- Test: osservabili consistenti con HMC singolo; τ_int(Q) e round trip con `replica_history`.

### Fuori da questo piano: O-REX e NEO-REX con fermioni

Rimandati a un piano successivo che parte da SNF (fase 4) e REX (fase 5). Nota per allora: il protocollo locale sull'alone del difetto acquista ΔS_pf (un solve per blocco, o la parte di blocco di DD-HMC se il blocco attivo copre l'alone); lo Jacobiano locale dello stout resta invariato; il test di bilancio dettagliato va esteso con S_pf.

### Fase 6: staggered

- N_f = 4 HMC esatto con tutti i test della fase 1 (det denso 768 x 768 su 4^4).
- N_f = 2 RHMC: Zolotarev, multishift CG, test della forza e di <exp(-ΔH)> = 1.
- Riferimenti: run nostro MILC/Grid su 8^4; Kennedy hep-lat/0607038 per il cumulante di Binder su 8^3 x 4.

## Dipendenze e parallelismo tra fasi

La spina dorsale è operatore di Dirac → HMC fermionico → NE-MCMC → SNF. REX parte dopo l'HMC e corre in parallelo. DD-HMC è un miglioramento laterale dell'aggiornamento, non un prerequisito. O-REX e NEO-REX sono fuori da questo piano.

```
giorno 1 ─┬─ A0 Dirac Wilson + solver ──► A1 forza + HMC ──► A3 NE-MCMC ──► A4 SNF (β | κ | bc)   ◄── obiettivo 1
          │                                   │
          │                                   ├──► D5 REX con difetto di gauge (swap già pronto)   ◄── obiettivo 2
          │                                   ├──► E2 DD-HMC (blocco locale, opzionale) ──► blocco stocastico di A4, update di D5
          │                                   └──► C2 HMC staggered N_f = 4 ──► C3 RHMC N_f = 2 ──► SNF e REX staggered
          ├─ B1 HMC pure gauge (integratori, reversibilità, exp(-ΔH)) ──► entra in A1
          ├─ B2 determinante denso 4^4 / 8^4, Metropolis esatto ─────────► test di A0, A1, A3, A4, D5
          ├─ B3 openQCD + Grid su Leonardo, run di riferimento ──────────► benchmark-compare
          └─ C1 Dirac staggered + fasi + test ─────────────────────────────► C2
```

Tracce:
- **A (spina dorsale, sequenziale):** 0 → 1 → 3 → 4. Un solo agente con tutto il contesto per stadio. L'SNF (A4), con i tre protocolli, è il primo obiettivo.
- **D (parallel tempering, dopo A1):** REX con difetto di gauge, aggiornamento HMC nelle repliche, swap locale già implementato. Secondo obiettivo; corre in parallelo ad A3 e A4 e condivide con A4 il protocollo in bc.
- **B (infrastruttura, dal giorno 1, indipendente):** HMC di pura gauge con integratori e test di reversibilità (il codice oggi ha solo heatbath), matrice densa e Metropolis a determinante esatto, build e run di riferimento di openQCD e Grid, checklist delle convenzioni. Tutto questo non tocca il codice fermionico e può andare in workflow.
- **C (staggered, parallela ad A):** l'operatore staggered con le sue fasi e i test densi (768 x 768 su 4^4) si scrive insieme a quello di Wilson; l'HMC N_f = 4 riusa l'infrastruttura di A1; l'RHMC viene dopo. SNF e REX staggered riusano A4 e D5 cambiando solo l'operatore.
- **E (DD-HMC, dopo A1, opzionale):** blocco locale per l'aggiornamento; entra nell'SNF come blocco stocastico alternativo e nel REX come update delle repliche. Si fa se A4 e D5 mostrano che l'HMC globale è il collo di bottiglia.

Prerequisito per il parallelismo: **fissare il giorno 1 l'interfaccia** dell'operatore (apply, apply_dagger, even-odd, forma del campo, convenzione di κ e delle bc) e dell'azione parametrica (`action`, `action_difference` per β, κ, bc) in un file piccolo e condiviso, altrimenti le tracce A, B, C, D si scontrano al merge. Ogni traccia su un branch figlio di `fermions` (o worktree degli agenti), merge su `fermions` a fine stadio.

Due avvertenze:
- Il parallelismo riduce il tempo di calendario, non i token. Se il collo di bottiglia è il saldo settimanale, due tracce attive alla volta sono il massimo sensato; la terza aspetta il reset.
- B3 (openQCD e Grid) è l'unica traccia che conviene lanciare subito a prescindere: costa poco in token, dipende dal build su Leonardo che può richiedere tentativi, e i suoi numeri servono a tutte le altre.

## Organizzazione del codice

- Pacchetto `src/neoqcd/fermions/` con `dirac.py`, `solver.py`, `pseudofermion.py`, `hmc.py`, `ddhmc.py`, `staggered.py`, `rhmc.py`.
- Interfaccia: l'azione usata da `distributedPT.py` (`action`, `action_difference`, `local_nf_action_change`) acquista un termine fermionico opzionale; con il difetto solo di gauge `action_difference` in bc non cambia.
- Test in `test/test_fermions_*.py`, tutti su CPU e su 4^4 o 2^3 x 4.
- Script in `main/main_hmc.py` per i benchmark, con il salvataggio delle configurazioni in `cnf_io`.

## Workflow multiagente (ultracode)

Regole generali:
- **Fable orchestra, rivede e giudica. Opus 5.5 scrive, lancia e legge.** Gli agenti Opus pesano sulla metà ordinaria del saldo settimanale, quelli Fable sulla quota Fable del 50%: la quota Fable va spesa solo in verifica e giudizio.
- **Sviluppo sequenziale in diretto, non in workflow.** Operatore di Dirac, solver, forza, HMC dipendono l'uno dall'altro: un solo agente con tutto il contesto batte una catena di consegne. Il workflow entra dove i compiti sono indipendenti (test, derivazioni da confrontare, revisioni, benchmark) o dove serve una seconda opinione.
- **Un workflow per stadio, non per fase.** Tra uno stadio e l'altro leggo il risultato e decido il successivo.
- **Sforzo basso per il lavoro meccanico** (sottomettere job, leggere log, raccogliere numeri), alto o massimo solo per i giudici.
- **Run solo su Leonardo**, via sotto-agente Opus; test unitari sul Mac.

### Chi fa cosa, per fase

| Fase | Sviluppo (diretto) | Verifica (workflow) | Run e raccolta | Giudizio |
|---|---|---|---|---|
| 0 Dirac + solver | Opus, con Fable sulle convenzioni (γ, κ, bc, fasi staggered) | `verify-module`: 3 derivazioni indipendenti di D e di γ5 D; test denso 4^4 scritti da agenti separati | Opus basso, coda debug | Fable: confronto tra derivazioni |
| 1 Pseudofermioni + HMC | Opus; Fable sulla forza | `verify-module` sulla forza (differenze finite, 3 confutatori) + `benchmark-compare` sui punti 4^4 e 8^4 | Opus basso; openQCD e nostro HMC | Fable sulle discrepanze |
| E DD-HMC (opzionale, parallela) | `design-panel` prima di scrivere; poi Opus | `verify-module`: fattorizzazione (3.5) con matrici dense; equivalenza con HMC pieno | Opus basso | Fable |
| 3 NE-MCMC | `design-panel` sul parametro del protocollo e sul lavoro con φ; poi Opus | test di Jarzynski contro det ratio esatti su 4^4, 3 confutatori | Opus basso | Fable |
| 4 SNF (β, κ, bc) | Opus; Fable sull'autograd della forza e sul lavoro nei tre protocolli | `verify-module` + `benchmark-compare` (ESS, osservabili vs HMC, exp(-W) vs Z esatta) | Opus basso, produzione per il training | Fable |
| 5 REX | Opus | riuso di `test_orex_detailed_balance` esteso; `benchmark-compare` su τ_int(Q) | Opus basso | Fable |
| 6 Staggered + RHMC | Opus; Fable su Zolotarev e multishift | `verify-module` + `benchmark-compare` contro Grid | Opus basso | Fable |

### I tre workflow riutilizzabili

**`verify-module`** (ogni modulo nuovo). Input: il modulo, la specifica matematica, i test esatti disponibili.
1. *Derive* (Fable, 3 agenti, sforzo alto, prompt da angoli diversi: dalla definizione nel continuo, dal paper di riferimento, dal codice esistente): ciascuno scrive la formula attesa (per esempio la forza) senza vedere il codice. Schema: espressione, convenzioni assunte, casi limite.
2. *Compare* (codice JS, nessun agente): le tre derivazioni coincidono? Se no, stop e si torna in diretto.
3. *Test* (Opus, pipeline su una lista di proprietà: hermiticità γ5, det denso su 4^4, forza vs differenze finite, reversibilità, teoria libera): un agente per proprietà scrive un test in `test/test_fermions_*.py` e lo esegue sul Mac.
4. *Refute* (Fable, 3 confutatori per ogni test fallito o sospetto, prompt "assumi che il codice sia sbagliato e trova dove"): il modulo passa se nessun confutatore trova un errore riproducibile.
5. *Critic* (Fable, 1 agente): cosa manca? Proprietà non testate, convenzioni non fissate. Il suo output è la lista del giro successivo.

**`benchmark-compare`** (ogni punto di benchmark). Input: lista di punti (reticolo, β, κ o m, codice di riferimento).
1. *Submit* (Opus, sforzo basso, pipeline per punto): sottomette il run di riferimento (openQCD o Grid) e il nostro, sulla coda giusta, e aspetta con Monitor.
2. *Collect* (Opus, basso): legge i log, converte le normalizzazioni (checklist delle convenzioni), calcola medie ed errori con il metodo Gamma già in `neoqcd.analysis`.
3. *Judge* (Fable, 1 agente per punto, sforzo alto): discrepanza entro errori? Se no, ipotesi ordinate per probabilità (convenzione, bc, termalizzazione, bug). Schema: verdetto, deviazione in σ, ipotesi.
4. *Report* (codice JS): tabella in `reports/fermions_benchmarks.md`.

**`design-panel`** (prima delle fasi 3 e E). Input: la domanda di disegno.
1. *Propose* (Fable, 3 agenti, sforzo massimo, angoli diversi: minimo costo, massima località, massima riusabilità del codice esistente): ciascuno propone un disegno con formule, costo per passo in solve, cosa cambia nel codice.
2. *Judge* (Fable, 2 giudici indipendenti): punteggio su correttezza, costo, rischio. Schema: punteggi e motivazioni.
3. *Synthesize* (Fable, 1 agente): disegno finale dal vincitore con gli innesti migliori degli altri. Lo leggo io e lo discutiamo prima di scrivere codice.

### Schizzo dello script di `verify-module`

```js
export const meta = {
  name: 'verify-module',
  description: 'Derivazioni indipendenti, test, confutazione e critica di un modulo fermionico',
  phases: [{ title: 'Derive' }, { title: 'Test' }, { title: 'Refute' }, { title: 'Critic' }],
}
const { module, spec, properties } = args
phase('Derive')
const angles = ['dalla definizione nel continuo', 'dal paper di riferimento', 'dal codice esistente in src/neoqcd']
const derivations = (await parallel(angles.map(a => () =>
  agent(`Deriva ${spec} partendo ${a}, senza leggere ${module}.`,
        { phase: 'Derive', effort: 'high', schema: DERIVATION })))).filter(Boolean)
if (!agree(derivations)) return { stop: 'derivazioni discordanti', derivations }
const tests = await pipeline(properties,
  p => agent(`Scrivi ed esegui un test di "${p}" per ${module} in test/, CPU, 4^4 o 2^3x4.`,
             { phase: 'Test', model: 'opus', schema: TEST_RESULT }),
  (t, p) => t && !t.passed
    ? parallel([0,1,2].map(i => () =>
        agent(`Assumi che ${module} sia sbagliato in "${p}". Trova l'errore e riproducilo. Angolo ${i}.`,
              { phase: 'Refute', effort: 'high', schema: VERDICT })))
        .then(v => ({ ...t, refuters: v.filter(Boolean) }))
    : t)
phase('Critic')
const missing = await agent(`Cosa non è stato verificato di ${module}? Proprietà, convenzioni, casi limite.`,
                            { phase: 'Critic', schema: MISSING })
return { derivations, tests: tests.filter(Boolean), missing }
```

Dimensioni tipiche: `verify-module` 10-15 agenti di cui 4-7 Fable; `benchmark-compare` 3 agenti per punto di cui 1 Fable; `design-panel` 6 agenti, tutti Fable. Il saldo Fable del progetto va quasi tutto nei `design-panel` e nei confutatori.

## Questioni aperte

1. Intervallo in β: proposta 5.45 → 5.6 a κ fisso (fase 4, passo 3), da confermare dopo la misura di t0 ai due estremi.
2. ~~Fare o no il modello di Schwinger come banco 2D~~ Chiusa (26 novembre): no, salvo problemi di NE-MCMC/SNF da isolare. I benchmark a 4^4 e 8^4 (openQCD, determinante esatto, Jarzynski esatta) e il 2D SU(3) già nel codice ne fanno le veci.
3. ~~Clover: quando~~ Superata: clover scritto e rivisto (13-14 novembre).
4. Il 12^3 x 24 a κ = 0.156: confermare dopo la misura di costo della fase 1 (stima ~1 giorno di A100).

## Riferimenti

- Bonanno, Clemente, D'Elia, Maio, Parente, arXiv:2404.14151.
- Lüscher, Comput. Phys. Commun. 165 (2005) 199, hep-lat/0409106.
- Urbach, Jansen, Shindler, Wenger, hep-lat/0506011.
- Hasenbusch, arXiv:1805.03560; Hasenbusch, Phys. Lett. B 519 (2001) 177, hep-lat/0107019.
- Orth, Lippert, Schilling, Phys. Rev. D 72 (2005) 014503, hep-lat/0503016.
- Abbott et al., PoS LATTICE2022 036, arXiv:2208.03832; Abbott et al., arXiv:2207.08945; Abbott et al., PRD 109 (2024) 094514, arXiv:2401.10874; arXiv:2502.00263.
- Albergo et al., arXiv:2202.11712; Finkenrath, arXiv:2201.02216.
- Kennedy, hep-lat/0607038; Clark, hep-lat/0510004; Clark, Joó, Kennedy, hep-lat/0209035.
- Caselle, Nada, Panero, arXiv:1801.03110.
- Bulgarelli, Cellini, Nada, Phys. Rev. D 111 (2025) 074517, arXiv:2412.00200 (SNF SU(3), protocolli in β).
- Jansen, Liu, hep-lat/9506020 (SU(2) N_f = 2 Wilson, 12^4).

## Stato al 7 novembre 2026

Branch `fermions`, 20 commit nella notte del 6-7 novembre, tutti con test verdi; nessun modulo SU(3) esistente modificato. Ogni modulo è stato scritto da un agente Opus e confutato da un agente Fable con derivazioni indipendenti e mutazioni deliberate; i rilievi sono entrati in commit di rifinitura separati. Dettagli, convenzioni e limiti in `doc/fermions.md`.

Fatto (verificato solo su 2D 4x4, 2^3 x 4, 2^4 e 4^4, sul Mac):
- Fase 0: operatore di Wilson, even-odd, CG/BiCGstab, matrice densa, spettro libero, correlatore pionico libero, log det. Staggered con fasi, even-odd, spettro libero.
- B1: HMC di pura gauge (momenti, forza dalle staple, leapfrog e Omelyan a più livelli, confronto con l'heatbath).
- Fase 1: pseudofermioni N_f = 2 even-odd, forza analitica (contro differenze finite e autograd su solve densi), HMC a due livelli, Metropolis a determinante esatto come riferimento indipendente, Hasenbusch.
- C2: pseudofermioni staggered (N_f = 2^{D/2}), forza, HMC, Metropolis esatto.
- Fase 3: `QCDAction` con parametro β, κ (o massa) o bc, blocchi HMC con stato (U, φ), NE-MCMC con identità di Jarzynski verificata contro i rapporti esatti dei determinanti nei tre protocolli (Wilson e staggered).
- Fase 4 passo 2: azione pseudofermionica come `autograd.Function` con backward dalla forza (nessuna retropropagazione nel CG), strati deterministici con S_pf nel lavoro, `FermionSNF` allenabile, log-Jacobiano di Haar verificato esattamente per SU(3).
- Fase 5: REX sul difetto di sola gauge con repliche HMC, swap senza solve, storia delle repliche, passo distribuito su `ParallelTempering`.
- Driver `main_hmc.py`, `main_snf_fermions.py`, `main_rex_fermions.py` con ripresa da checkpoint; job di debug per Leonardo (non lanciati).

Da fare, in ordine:
1. Primi run su Leonardo (coda di debug): `job/debug_hmc_fermions.sh` (4^4 β = 1, κ = 0.1 con log det esatto; 8^4 β = 5.6, κ = 0.153), poi `debug_snf_fermions.sh` e `debug_rex_fermions.sh`. Nessun codice fermionico ha ancora girato su GPU.
2. openQCD e Grid su Leonardo per i punti 4^4 e 8^4 (traccia B3).
3. Fase 4 passo 3: training SNF nei tre protocolli ai punti di benchmark; confronto con HMC e con i flussi MIT; costo in solve per configurazione.
4. SNF con strati per staggered (in corso), RHMC N_f = 2 staggered, clover, DD-HMC (opzionale), protocollo a fisica costante.
5. Rilievo ereditato dal codice puro gauge: la regola "2x" di `Flow._full_logdet` per SU(2) non è il Jacobiano di Haar esatto (errore relativo ~1e-3 a ρ = 0.01-0.1); per SU(3) il log det dello strato è esatto a 1e-14.

## Aggiornamento del 13 novembre 2026

Fatto dal 7 novembre: Hasenbusch e parte staggered di azione/SNF confutati e rifiniti; RHMC per staggered con radice (CG multishift, Zolotarev e Remez); termine clover per Wilson; job di debug spostati sul worktree di test di Leonardo (`neoqcd_test`, mai il checkout di produzione).

Primo run su GPU (A100, complex128, job 64423735, commit 4a95cca): il codice gira su CUDA senza modifiche.
- 4^4, β = 1, κ = 0.1: accettanza 0.9925(25), <exp(-dH)> = 1.00021(59), <P> = 0.06091(19), <log det> = 0.9295(50), 0.81 s per traiettoria.
- 8^4, β = 5.6, κ = 0.153: incompleto (30 minuti finiti in termalizzazione); accettanza 0.957, 154 iterazioni CG per solve, 5.8 ms per iterazione, 20.6 s per traiettoria.
- Il costo per iterazione cresce solo di 2 volte per 16 volte il volume: il kernel è dominato dal lancio delle operazioni, non dall'aritmetica. Le stime di costo della tabella dei benchmark erano troppo ottimistiche di circa un ordine di grandezza a 8^4.

### Fase P: prestazioni (solo dopo la validazione)

Decisione del 13 novembre: CUDA graph e kernel Triton entrano nel piano, ma solo quando la correttezza è chiusa (benchmark 4^4 e 8^4 contro determinante esatto e openQCD/Grid). Fino ad allora si misura soltanto.
1. Misura: `main/bench_fermions.py` (operatori, CG con e senza sincronizzazioni con l'host, forze, varianti del termine di hopping con tabelle di indici e proiezione di spin, replay con CUDA graph, conteggio dei kernel).
2. Ottimizzazioni a costo zero di rischio, ammesse anche prima: batch più grandi, CG senza sincronizzazioni a ogni iterazione, operatore even-odd su metà reticolo.
3. Dopo la validazione: CUDA graph per l'applicazione dell'operatore e per l'iterazione del CG (come già fatto per gli sweep di pura gauge), poi kernel Triton per il termine di hopping fuso (shift, moltiplicazione SU(3), proiezione di spin in un solo kernel) e per l'aggiornamento dei link. Ogni variante veloce resta dietro un'opzione e ha un test di uguaglianza con la versione di riferimento.
4. Precisione mista (solve in complex64 con correzione in complex128) e supporto complex64 degli operatori, oggi assente.

### Dopo la fase P (decisione del 13 novembre)

1. **DD-HMC** (Lüscher 2005): da fare, non più opzionale. Blocchi con bc di Dirichlet, link attivi, complemento di Schur; blocco attivo sulla regione del difetto per avere un aggiornamento locale anche con i fermioni. Viene dopo la validazione e le ottimizzazioni.
2. **Bordi aperti con i fermioni: sono quelli di Bonanno, già implementati** (precisazione dell'utente, 13 novembre). Il difetto agisce solo sull'azione di gauge, i fermioni restano (anti)periodici, lo swap e il lavoro in bc non costano solve. Nessun operatore di Dirac con bordo aperto è previsto. Resta da fare solo l'uso su reticoli veri: difetto di taglia L_d come nel paper di pura gauge, scala ottima, e il driver multi-GPU con un gradino per rank.

## Aggiornamento del 14 novembre 2026: HMC validato contro openQCD

openQCD 2.4.3 installato su Leonardo in `/leonardo_work/INF26_sft/ecellini/openqcd_ref/` (Wilson N_f = 2, c_sw = 0, bc type 3, quark antiperiodici nel tempo; plaquette openQCD = 3 x la nostra). Nostro HMC: operatore veloce su metà reticolo (`--fast`, doppia precisione), A100.

| Punto | openQCD | neoqcd | Differenza |
|---|---|---|---|
| 4^4, β = 1.0, κ = 0.1 | 0.060765(28) (66k traiettorie) | 0.06091(19) riferimento; 0.06084(19) veloce | -0.75σ; -0.4σ |
| 8^4, β = 5.6, κ = 0.153 | 0.5661(5) (2.5k traiettorie) | 0.56609(29) (traiettorie 121-342, 16 repliche) | -0.02σ |
| 8^4, β = 5.6, κ = 0.1545 | 0.5687(3) | non ancora fatto | |

Note: a 8^4 da partenza fredda servono circa 115 traiettorie di termalizzazione; τ_int(P) ≈ 12-26 traiettorie in entrambi i codici, quindi l'errore va preso dalla dispersione delle repliche, non dal binning. Sul 4^4 anche <log det> esatto: 0.9295(50) riferimento, 0.9248(50) veloce.

Prestazioni misurate (A100, complex128): operatore normale di riferimento 3.1e6 siti/s; metà reticolo con prodotto di colore a broadcast 2-2.8e7 siti/s; solve completo 6-9 volte più veloce; HMC a 8^4 7.9 volte più veloce per replica (0.65 s per traiettoria per replica, 144 iterazioni CG per solve). complex64 dà 1.5-1.65x, la precisione mista solo il 10-20%. Ora domina la banda di memoria del termine di hopping: è il bersaglio del kernel fuso (fase P, punto 3).

Stato dei moduli dal 7 novembre: Hasenbusch, staggered in azione/SNF, RHMC (anche a masse leggere), clover (convenzione openQCD di default) scritti, confutati e rifiniti; REX per reticoli veri (difetto L_d, scala ottima, driver multi-GPU) scritto, non ancora confutato né girato su GPU; strato veloce scritto e validato dai numeri sopra, non ancora confutato.

Prossimi passi: (1) confutazione dello strato veloce e del REX esteso; (2) estendere lo strato veloce ad azione/SNF/REX (oggi solo `main_hmc`); (3) pilota REX a 4 GPU e pilota NE-MCMC/SNF su 4^4 nella coda di debug; (4) punto κ = 0.1545 e completamento dell'8^4 in produzione; (5) kernel fuso; (6) DD-HMC.

### Piloti su GPU del 14 novembre (4^4, β = 5.6, commit aa81e64)

Entrambi i driver girano su A100 senza errori (primo run con NCCL del driver distribuito). Non sono ancora fisica.

- **NE-MCMC, κ 0.153 → 0.1545 in 8 passi, 256 campioni:** dF = -4.9993(118), ESS 0.966, <W> = -4.982. Il protocollo è troppo facile: il flusso non ha margine.
- **SNF, stessi parametri, 20 passi di Adam, 128 campioni:** dF = -5.147(157), compatibile a 0.9σ (conferma di Jacobiano e contabilità del lavoro su GPU), ma ESS 0.255 e dissipazione 0.90 contro 0.017: peggio del NE-MCMC. Lo strato stout parte lontano dall'identità (|log J| ≈ 130) e 20 passi a lr 1e-3 sono rumore. Da verificare: il parametro iniziale registrato vale 1.56e-4 con `--rho-init` 1e-3.
- **REX a 4 GPU, scala [0, 1/3, 2/3, 1], L_d = 2, 100 passi:** etichette corrette, <exp(-dH)> = 1 su ogni gradino, plaquette crescente con bc (0.5506 → 0.5761), ma accettanza degli scambi 3.5% / 0.5% / 0%: nessun round trip. Servono circa 10-15 gradini (scala ottima dai dati di questo run) e migliaia di passi.

Per renderli significativi: (a) SNF: protocollo più duro (meno passi o Δκ più grande, così che l'ESS del NE-MCMC scenda ben sotto 1), partenza dall'identità con lr ≤ 1e-4, training lungo in produzione; (b) REX: scala ottima, più gradini per GPU con `--allow-shared-gpu` o più nodi, run in produzione. Su 4^4 il costo è dominato dalla latenza (3.1 s per traiettoria con 4 o 16 catene): i batch grandi sono gratis.

### Aggiunte ancora da fare (elenco concordato il 14 novembre)

| Voce | Stato | Cosa manca |
|---|---|---|
| Kernel fuso per il termine di hopping | in corso | backend disponibile su Leonardo senza installazioni, benchmark |
| Strato veloce per staggered, clover, Hasenbusch | non iniziato | oggi solo Wilson semplice |
| Rete residual | in parte | lo strato residual gira nell'SNF fermionico (gradiente verificato), ma solo con la configurazione di default: mancano iper-rete, convoluzioni a link congelati, test dedicato |
| DD-HMC | non iniziato | blocchi con bordo di Dirichlet, link attivi, complemento di Schur, forza del termine residuo; validazione contro Lüscher 2005 |
| Training dei flussi con REX | non iniziato | portare ai fermioni il training a path gradient sulla scala di repliche di `cnf_training.py`; ponte verso NEO-REX |
| Flusso sugli pseudofermioni | non iniziato, ricerca | trasportare φ insieme a U per togliere il rumore dello pseudofermione dal lavoro; compare uno Jacobiano fermionico, esatto e a basso costo solo in forme ristrette (operatori a blocchi, massa più pesante) |

Ordine proposto: kernel fuso e strato veloce per gli altri operatori; rete residual completa; DD-HMC; training con REX; flusso sugli pseudofermioni. Per l'ultimo, prima misurare quanto pesa il rumore di φ nella dissipazione: nel pilota in κ un salto singolo a φ fisso ha ESS 0.48 contro 0.97 con otto passi, quindi la domanda è se un flusso su φ batte "più blocchi stocastici" a parità di solve.

Note sul training SNF (14 novembre): lo stimatore è blockwise (ingressi degli strati staccati, un solve per strato, gradiente di S_pf dalla forza), come `blockwise_training_forward`. Lo Jacobiano dello strato è solo quello di gauge: φ resta fermo e la parte fermionica entra nel lavoro come S_pf(U', φ) - S_pf(U, φ). Il pilota SNF era rumore fin dal primo passo perché lr = ρ iniziale = 1e-3 (il primo passo di Adam sposta ogni parametro di ~lr): usare `--layers smearing_signed --rho-init 0 --lr 1e-4 --lr-warmup k`.

## Chiusura del 14 novembre 2026 (mattina)

Fatto in questa sessione, tutto su `fermions` (pushato) salvo dove indicato:
- **Metodo Gamma** (`obs.py`, codice di pura gauge): errore di lunghezza di una fetta in `_compute_drho` corretto sul branch separato `fix-gamma-drho` (commit 8f83515, worktree `../neoqcd-fix-gamma`), poi unito a main (3eecc1b, 16 novembre) e arrivato su `fermions` con il merge del 20 novembre.
- **Strato veloce** esteso ad azione parametrica, NE-MCMC, SNF, REX; varianti veloci per staggered e Hasenbusch (`fast_terms.py`).
- **Kernel fuso CUDA** (`fused.py`, nvcc + ctypes, nessuna installazione): 3.5e8 siti/s in doppia e 7e8 in singola su A100; solve a 16^4 batch 16 in 0.22 s (0.14 in precisione mista) contro 13.3 s del codice iniziale. HMC a 8^4 validato con il kernel fuso: P = 0.56637(20) (openQCD 0.5661(5)), 0.20 s per traiettoria per replica (5.15 all'inizio, 0.64 con lo strato veloce). I solve sono ora il 44% della traiettoria: il prossimo bersaglio sono forza di gauge, forza fermionica e aggiornamento dei link.
- **SNF**: strato stout con segno (partenza esatta dall'identità), riscaldamento del learning rate, rete residual completa (statica e iper-rete, convoluzioni a link congelati) con condizionamento indipendente dal protocollo.
- **DD-HMC** (`ddhmc.py`): completo su reticoli piccoli, confutato e rifinito; non ancora nei driver né nello strato veloce; lo schema di traslazione "luscher" va confrontato con le eq. C.1-C.2 del paper.

Non ancora confutati da un revisore indipendente: strato veloce esteso (azione/SNF/REX), `fast_terms.py`, `fused.py` e la sua integrazione nel driver, rete residual, strato con segno. Le varianti veloci di staggered e Hasenbusch e lo strato veloce in SNF/REX non sono mai girati su GPU.

### Prossima sessione, in ordine
1. Confutazione Fable dei moduli elencati sopra.
2. Kernel fuso per il resto della traiettoria (forze e aggiornamento dei link) e per staggered; kernel fuso in `QCDAction`/SNF/REX.
3. Run veri, in produzione: training SNF (strato con segno o residual, protocollo più duro del pilota), REX con scala ottima e più gradini, 16^4 con il punto `w16`.
4. Training dei flussi con REX; flusso sugli pseudofermioni.

### Fase di pulizia (a codice fermo)
I file separati sono serviti a far lavorare più agenti in parallelo; vanno riuniti in commit di soli spostamenti e accorpamenti, con la suite come rete di sicurezza (stessi numeri prima e dopo):
- un solo operatore per tipo (oggi `dirac.py`, `fast.py`, `fused.py`, `fast_terms.py`, `staggered.py`), con il motore come opzione;
- una base comune per i termini pseudofermionici (cache, refresh, controllo di convergenza duplicati tra Wilson, staggered, RHMC, Hasenbusch, clover e le loro varianti veloci e parametriche);
- le copie fatte per non toccare file altrui (formula della forza in `snf_layers.py`, aritmetica dell'azione in `rex.py`);
- gli argomenti, i checkpoint e i riepiloghi comuni ai driver, oggi condivisi con import incrociati tra script;
- helper ed ensemble dei test, ricostruiti in più file;
- infine la ristrutturazione grande: sottopacchetti per puro gauge e parti comuni, e sparisce `_gauge.py`.

## Sessione del 20 novembre 2026

Stato alla chiusura: tutto committato e pushato su `fermions`; worktree di test su Leonardo allineato allo stesso commit. Nessun job in coda.

Fatto:
- **Merge di `main`** (e958192; 35 commit di pura gauge: kernel fusi HBOR/stout/placchetta, protocollo ai punti interni, topologia, resume, fix del metodo Gamma). Nessun conflitto, nessun numero dei test cambiato; un solo test adattato (il metodo Gamma ora funziona).
- **Revisione avversariale (Fable) dei moduli mai rivisti**: strato veloce (`fast.py`, `fast_terms.py`, opzione `fast` in azione/SNF/REX), kernel fuso (`fused.py`), strati SNF (con segno, residual, `PseudofermionAction`). Nessun errore di fisica; corretti tutti i difetti trovati (guardie, casi limite, cache dei kernel, CG misto con campioni NaN, checkpoint a due generazioni, `--load-flow` che confronta il protocollo, diagnostica di biiettività e di convergenza nei driver SNF/REX) e uccise le mutazioni sopravvissute.
- **Cambi di default**: driver SNF con `--layers smearing_signed --rho-init 0`; `smearing` con lr >= |rho-init| rifiutato.
- **Corse GPU (debug, torch 2.0)**: suite completa 500 test OK; kernel fuso su `cuda:1` e stream non di default OK; w4f bit a bit identico al 14 novembre, P = 0.06084(19) contro openQCD 0.060765(28); prime corse di staggered e Hasenbusch veloci (uguali al riferimento, 2.5x più veloci a 4^4); NE-MCMC veloce dF = -5.0141(119), ESS 0.965; REX distribuito su 4 GPU senza errori, 1.39 s/passo.
- **DD-HMC**: schema `"luscher"` corretto sull'appendice C di hep-lat/0409106 (il vecchio schema resta come `"odometer"`); nel driver (`--dd-blocks`, `--dd-translation`, `--n-block-substeps`), termini di blocco e di Schur veloci e fusi (`fast_ddhmc.py`), resume bit a bit; rivisto da Fable (nessun errore algoritmico). Corretto il difetto C1 (e292350): i solve di Schur ora garantiscono il residuo del sistema in D con passate di correzione.
- **Kernel fusi per il resto della traiettoria** (`fused_hmc.py`, `--md-kernels none|all|gauge_force,update,fermion_force,cg`): completi su emulazione CPU, MAI girati su GPU.
- **Training PG con fermioni** (`pg.py`, `_gauge_cnf.py`, `main/main_pg_fermions.py`, `job/debug_pg_fermions.sh`): metodo invariato, termine pseudofermionico con il phi della replica tenuto fisso (opzione "a"), gradiente lungo il flusso con 2 solve senza retropropagazione nel CG; validato contro l'autograd denso (1e-13), a kappa = 0 bit a bit uguale al puro gauge. Mai girato su GPU. La scelta dell'opzione (a) è stata presa dall'orchestratore: da confermare con l'utente (alternative: baseline quenched a beta abbinato; traccia stocastica per l'obiettivo marginale).

Risultati da ricordare:
- `dd8` (8^4, blocchi 4^4, 200 + 300 traiettorie da freddo) NON è termalizzato: la placchetta scende ancora (0.5721, 0.5704, 0.5686 sui terzi) verso 0.5661(5). Integratore troppo fine (accettanza 99.7%, dH rms 0.0085): usare tau 1-2. Costo 0.31 s per replica-traiettoria contro 0.20 dell'HMC normale, cioè 17x per link attivo: senza solve locali ai blocchi il DD non conviene.
- Pilota SNF: 20 passi di Adam a lr 1e-3 abbassano l'ESS da 0.98 a ~0.2: lr troppo alto per questo protocollo.
- Hasenbusch a 8^4 con kappa' = 0.14 non ottimizzato costa 1.9x il Wilson semplice.
- Il wrapper del kernel fuso ha +18 microsecondi per chiamata dopo le correzioni (pesa solo a 4^4, +6%).

### Da dove riprendere, in ordine
1. Suite fermionica completa sul Mac e su GPU sullo stato finale (dopo gli ultimi 15 commit è stata lanciata sul Mac a fine sessione: vedere l'esito nel messaggio di chiusura).
2. GPU, coda di debug: `GRID=0 sbatch job/debug_bench_fermions.sh` (gemelli CUDA dei nuovi kernel e tempi per componente), poi `MODE=validate sbatch job/debug_bench_fermions.sh` (punto w8f con `--md-kernels all`, placchetta contro 0.5661(5)); `job/debug_pg_fermions.sh` (pilota PG, 8^4, 4 GPU).
3. Resto delle correzioni del DD-HMC: C2 (il refresh di Schur deve sempre sollevare errore; azzerare phi_R e S_old in `refresh`), test per le sette mutazioni sopravvissute (ciclo su link di Haar per ogni modo, tolleranze distinte per ogni solve, lettura dei sottopassi e degli schemi nel driver, blocchi non cubici, resume con `random`/`none`), nits; poi il test statistico lento del DD (`NEOQCD_SLOW=1`, ~21 min) perché C1 cambia il solver. Dettagli nel rapporto di revisione in scratchpad `review_dd/` (può sparire: i punti sono elencati qui).
4. Validazione fisica del DD: opzione di partenza da una configurazione termalizzata in `main_hmc.py` (`--start` accetta solo cold/hot), poi DD da w8f con tau 1-2.
5. PG: sezione in `doc/fermions.md` (derivazione nel docstring di `pg.py`), revisione Fable di `pg.py` e di `fused_hmc.py` (non ancora riviste), poi decisioni dell'utente: opzione (a) sì/no, misura del rumore di phi per rung, baseline quenched.
6. Corse vere in produzione (budget da decidere): training SNF con lr più basso, REX con scala ottimale a 10-15 rung, punto w16, kappa = 0.1545, training PG.
7. Flow sugli pseudofermioni (ricerca); fase di pulizia (ora anche: un solo macchinario per i kernel tra `neoqcd/fused.py` e `fermions/fused.py`, `_gauge_cnf.py` dentro `_gauge.py`, `stats["shifts"]` nel driver, sezioni 1, 3 e 4 di `doc/fermions.md` da aggiornare con DD e PG).

## Decisioni del 26 novembre 2026

**Termine fermionico del PG: opzione (a) confermata dall'utente**, almeno fino al flusso sugli pseudofermioni. Motivazione, da tenere per quando quel flusso arriva:
- La formulazione generale è quella congiunta su (U, φ), con un flusso congiunto (U, φ) → (T(U), G(U, φ)). L'opzione (a) è il caso G = identità: il metodo PG di pura gauge applicato senza modifiche alla distribuzione exp(-S_g - φ†M⁻¹φ). Con un flusso su φ, di velocità F_φ, il residuo acquista F_φ·∇_φ S_pf - div_φ F_φ e il metodo resta lo stesso.
- L'obiettivo marginale (c) è il caso del trasporto esatto del condizionale, φ_t = D̂†(U_t) η con η fisso: S_pf resta costante lungo il flusso e div_φ F_φ = F·∇ log det M, quindi il residuo congiunto diventa quello marginale, indipendente da φ. La traccia stocastica di (c) è lo Jacobiano di questo trasporto stimato con Hutchinson.
- Nel training la loss è lineare in ξ, quindi una traccia stocastica non distorta basta. Nel campionatore (lavoro SNF, accettanza di uno swap) serve invece lo Jacobiano esatto campione per campione, perché exp(-W) non è lineare. Il trasporto esatto ha come Jacobiano det M(U')/det M(U), proprio il rapporto che si vuole evitare: un flusso su φ usabile nel campionatore deve avere uno Jacobiano esatto ed economico (forme ristrette: blocchi, massa più pesante).
- La media su φ di (a) dà il valore giusto del termine marginale, ma non il suo gradiente (esempio scalare: c'è un termine in più f (m'/m)^2). L'ottimo congiunto è un compromesso tra trasportare la marginale e non spostare U lontano da dove φ è stato estratto, ed è la quantità che vede un'accettanza a φ fisso.

Da aggiungere al pilota PG (`job/debug_pg_fermions.sh`, punto 2 dell'elenco del 20 novembre):
1. Rumore di φ per rung: varianza su φ del termine fermionico di ξ a U fisso, confrontata con la varianza del residuo di gauge. Se è piccola, (a) e (c) coincidono in pratica.
2. Baseline quenched (b): flusso di pura gauge allenato al β con la stessa placchetta, nessun solve; misura quanto vale il termine fermionico rispetto ai suoi 2 solve per catena.

L'opzione (c) si riprende con il flusso sugli pseudofermioni (punto 7).

## Sessione del 27-28 novembre 2026

Regole operative nuove (utente, 27 novembre): nessun test sul Mac (nemmeno i test unitari); ogni test e ogni run va su Leonardo nella coda di debug (`boost_qos_dbg`, limite per utente 2 job in esecuzione e 4 sottomessi, condiviso con le altre sessioni), mai nella coda seriale. Script: `job/debug_tests_fermions.sh <moduli> [-- comando]` (moduli mirati, o suite intera senza argomenti, con un eventuale pilota nello stesso job). Il codice arriva su Leonardo con bundle git; ogni agente ha un proprio worktree in `/leonardo_work/INF26_sft/ecellini/ferm_wt/<tag>`.

Fatto (tutto su `fermions`, pushato):
- **Merge di `main` 8eae43f** (3b58a36; kernel della classe residual, PG sulla patch del difetto con azione locale, scala PINN, pesi per rung). Nessun conflitto; suite verde su GPU.
- **Revisione Fable di `fused_hmc.py`**: nessun errore nei numeri (ogni formula confrontata con il riferimento). Difetti ai bordi corretti (a7b2535, 21f3483): guardie di autograd incomplete, cache dei pesi del difetto indicizzata per `id()` (forza sbagliata fino al 78% dopo il riuso di un id; nessun driver la raggiungeva), sincronizzazione per ogni forza di gauge; 30 mutazioni, tutte uccise. `main_hmc.py`: la chiave di resume contiene i kernel risolti, `--allow-kernel-change`, `run.segments` (f27bf9c).
- **Kernel MD su GPU, prima corsa e validazione**: traiettoria 3.1x più veloce (8^4, B = 16: 2.676 -> 0.861 s; 16^4: 39.24 -> 12.76 s), dH invariato entro 4e-11. Punto w8f con `--md-kernels all`: P = 0.56626(14) (taglio a 150 traiettorie da freddo; openQCD 0.5661(5), nostro 0.56637(20)), 0.078 s per replica-traiettoria contro 0.20. A 16^4 i solve sono il 90% della traiettoria. Nota: `--therm 100` del job di validazione è corto da freddo, usare 150 o più.
- **DD-HMC**: C2 corretto (il refresh di Schur solleva sempre errore su un solve non convergente e azzera lo stato), test per le mutazioni sopravvissute (21/21 uccise), nits, test lento ripassato dopo il cambio di solver (fa910c6); `main_hmc.py --start-config` / `--start-replicas` (fbf716d); punti `dd8s`, `dd8t` (0a35ee8, 508678e). Validazione fisica a 8^4 dalle configurazioni w8f termalizzate, blocchi 4^4, tau = 2, passi 3:2:4: P = 0.56678(43), tau_int = 78(31) traiettorie, accettanza 0.708(7), <exp(-dH)> = 1.004(13). Con 2 passi di Schur l'integratore è instabile. Costo: 0.56 s per replica-traiettoria, circa 40x peggio dell'HMC fuso per campione indipendente di placchetta: con blocchi 4^4 a 8^4 il DD non conviene.
- **Revisione Fable del PG fermionico**: matematica e fisica giuste (residuo, prodotto Hessiano-vettore a due solve completo, cancellazione di S_pf negli swap). Corretti i difetti minori e uccise le mutazioni (eebde25); opzioni del trainer di pura gauge portate (eta dell'iper-rete, pesi per rung, azione locale per la parte di gauge, fase di misura); sezione 5d di `doc/fermions.md` (26dfcda); modi smoke/pilot/evaluate dello script (79d8d00). Osservazione della revisione: con l'opzione (a) la varianza PINN ha un pavimento Var_phi(E[d_c S_g | phi])/V che nessun campo toglie.
- **Primo pilota PG su GPU** (8^4, 4 GPU, 8 rung uniformi, ~120 epoche, 10.8 s/epoca): accettanze degli swap con flow 0.67, 0.80, 0.57, 0.21, 0.28, 0.63, 0.27 contro 0.40, 0.63, 0.21, 0.17, 0.15, 0.37, 0.10 senza; la loss quenched (senza solve) dà le stesse accettanze entro gli errori (differenze tra -0.018(3) e 0.012(8)); il rumore di phi è il 2.5-25% della varianza PINN per rung; beta quenched abbinato 5.785(3). Indicazione, non conclusione (poca statistica, kappa lontano dal limite chirale).
- **Flow sugli pseudofermioni**: nota di design `doc/pseudofermion_flow.md` (una mappa lineare su phi è una fattorizzazione del determinante; statistica esatta del rumore) e prime misure (`pf_noise.py`, `main/measure_pf_noise_fermions.py`; 31f2f4a, 5af9e1d, 454893b). Risultati: per un salto in kappa il rumore di phi domina il lavoro (r = sigma^2_phi/V_U = 4.3 a 4^4, 2.4-4.1 a 8^4); ESS di un salto di 1.5e-3 a 8^4: 0.09 con un phi, 0.48 con 16, tetto 0.57(14). Filtro ultravioletto: guadagno 1.6-1.7 (livello 2), 2.1-2.6 con coefficienti (0.5, 0.5) per il salto in kappa; 3-4 per uno strato stout. Hasenbusch dentro il lavoro: guadagno 1. Blocchi: utili solo per mappe a distanza >= 2 dal bordo del blocco (guadagno 36(6)).

Piloti della notte (coda di debug; alle 03:37 UK è scaduto il certificato ssh di CINECA: gli ultimi job sono girati ma non sono stati letti, i comandi per riprenderli sono in scratchpad `pg/when_back.md`, `snf/when_back.md`, `rex/when_back.md`, che può sparire; i risultati restano su Leonardo in `ferm_wt/{pg,snf,snf2,rex}/output`):
- **PG, secondo ensemble** (w8f, indipendente): accettanze con flow 0.37-0.69 contro 0.14-0.47 senza; congiunta meno quenched -0.016(10), -0.021(12), poi |d| <= 0.006. Costo: 10.8 s/epoca (traiettoria 8.7 s; loss 2.1 s, di cui 1.0 s il termine fermionico con i suoi 2 solve, contro 0.45 s della loss quenched). Rumore di phi 3-37% della varianza PINN per rung; pavimento compatibile con zero (errori 0.15-1.3). Per risolvere un effetto di ~0.01 in accettanza: ~2000 epoche per loss (~18 ore-GPU per le tre varianti) più ~3 ore-GPU di valutazione. Non integrato: `wip/pg` f919e96 (tabelle di valutazione riscritte a ogni misura, `--start-config`/`--therm`/`--warmup` non bloccano più il resume, asserzione M16), in attesa del job 65398894.
- **SNF** (4^4, 4 passi, ~200 passi di Adam dall'identità, 512 campioni, job 65397465): sul protocollo beta 5.5 -> 5.6 lo stout con segno a lr 1e-4 porta l'ESS da 0.233(77) a 0.580(21), lavoro appaiato -0.232(52), varianza di dF a pari solve 2.3-5x più bassa (costo del training escluso); dissipazione dell'SNF a 4 passi uguale a quella del NE-MCMC a 8. Sul protocollo kappa 0.145 -> 0.153 guadagno marginale (ESS 0.226(36) -> 0.266(36), -0.038(20)): lo strato non impara, lavoro dominato dal rumore di phi. lr 3e-4 è già troppo per lo stout. Codice su `wip/snf` (separazione del lavoro in salto / gauge / fermione, valutazione appaiata), non integrato; secondo job 65398987 non letto.
- **REX** (8^4, beta 5.6, kappa 0.153, difetto cubico; driver a processo singolo con kernel fusi e MD: 0.052-0.058 s per configurazione-traiettoria): scala uniforme L_d = 2 con 10 rung: accettanze 0.58 -> 0.28 per gradino, 16-17 round trip in ~575 passi (T_rt ~ 170-200 passi, sottostimato); L_d = 3 con 14 rung: collo di bottiglia 0.11-0.16 vicino a bc 0.8-0.9, 0-1 round trip. Lunghezza termodinamica Lambda = 10.87(6) (L_d = 2), 19.00(9) (L_d = 3), rapporto 1.748(13). `optimal_ladder.py` legge la storia fermionica e predice le accettanze misurate. Placchetta al rung periodico 0.56636(10). Corse sulle scale ottimali lanciate ma non lette. Codice su `wip/rex` 65032f3 (`main_rex_fermions.py --fast --kernel cuda --md-kernels all`, `--start-repeat`, `--max-run-minutes`, `job/debug_rex_fermions_ladder.sh`), non integrato: un test da correggere già corretto ma non girato.

Proposte in attesa della decisione dell'utente (non costruite):
1. Sotto-passi con refresh di phi nei salti in kappa di NE-MCMC/SNF (esatto, poche ore): le misure dicono r > 1. **Approvato dall'utente il 28 novembre come cosa da fare, non come prima cosa**: poi rifare il pilota SNF in kappa (nel primo il gradiente era sommerso dal rumore di phi) e solo dopo decidere sul filtro. Motivo: un protocollo verso il continuo a fisica costante deve muovere kappa insieme a beta.
2. Termine pseudofermionico filtrato (livello 2) per gli strati di gauge allenati.
3. Blocco di Dirichlet esatto attorno al difetto solo se il flow del NEO-REX resta confinato nel cuore del blocco.

### Da dove riprendere
1. Stato alla chiusura (28 novembre, 08:50 UK): nessun agente attivo, nessun job in coda; `neoqcd_test` su Leonardo allineato a `fermions`; i branch di lavoro `wip/snf` e `wip/rex` sono su origin e su Leonardo. Il commit del PG rimasto in sospeso è integrato (test del job 65398894 verdi: 64 test). Restano da fare:
   - **SNF** (`wip/snf` b7874e5, 8 commit WIP da ridurre a due): i test del job 65398987 sono verdi (23 test) allo stato 08bffc5, gli ultimi commit (intervallo del protocollo per corsia nello script, doc) non sono girati; leggere i numeri del job (corsie a K = 400, residual a lr 1e-3, residual sul protocollo in kappa, separazione del lavoro) in `ferm_wt/snf2/output` su Leonardo.
   - **REX** (`wip/rex` 65032f3, 5 commit WIP): nel job 65398036 falliscono 2 sottotest di `test_fermions_rex_kernels` (artefatto del test: `cg_kernel_used` guarda solo l'ultimo solve); la correzione è nel branch ma non è girata. Leggere le corse sulle scale ottimali in `ferm_wt/rex/output` su Leonardo; poi il job di estensione descritto nelle note.
   - Note di ripresa degli agenti, script di analisi e copia dei risultati locali della notte: `.resume_2026-11-28/` nel worktree (ignorata da git, 13 MB; cancellare a lavoro ripreso). Branch locali con soli strumenti di mutazione, non da integrare: `wip/dd`, `wip/infra-fixtest`, `wip/infra-review`. Worktree della notte su Leonardo in `ferm_wt/` (contengono gli output dei run: non cancellati).
   - Una suite fermionica intera sull'ultimo commit (l'ultima intera è a 0a35ee8: 638 test; dopo sono entrati solo moduli testati singolarmente e documentazione).
2. Decisioni dell'utente: le tre proposte qui sopra; ore di produzione; se il termine fermionico del PG vale i suoi 2 solve (ripetere il confronto con più statistica e a kappa più vicino al critico prima di toglierlo).
3. `fused.py` (hopping): stessi due controlli mancanti corretti in `fused_hmc.py` (device della libreria contro quello dei tensori, allineamento a 16 byte).
4. Solve: a 16^4 sono il 90% della traiettoria; il prossimo guadagno è lì (precisione mista nel CG fuso, deflazione, Hasenbusch ottimizzato).
5. Fase di pulizia (elenco del 14 e del 20 novembre), a codice fermo.

## Sessione del 4-5 dicembre 2026

Cambio di rotta (utente, 4 dicembre): i flow in kappa, il filtro ultravioletto e il flow su phi restano da parte. Il prossimo obiettivo è O-REX e NEO-REX con N_f = 2 come prova di principio (beta 5.6, kappa 0.153, il punto del modello C di arXiv:2401.10874), con gli update del protocollo in un solo dominio attorno al difetto e HMC su tutto il reticolo ai rung; poi strati smearing e residual nel NEO-REX. Lo fa un altro agente, dal piano `orex_neorex_fermions_plan.md` (in inglese, autosufficiente). Questa sessione chiude la parte standard; staggered, clover e RHMC restano da validare su GPU (fine settimana del 5-6 dicembre). Lo scan in n_rep e n_step è rimandato alla sessione successiva.

Fatto nella notte del 4-5 dicembre:
- **`wip/snf` integrato** (c11f9b7, 8b88a80; job 66238134 verde, 170 test): separazione del lavoro in salto, parte di gauge e parte fermionica degli strati; script del pilota a coppie SNF / NE-MCMC. Numeri del secondo job: allenare più a lungo non serve (differenze nel lavoro +0.009(21) e +0.029(13) tra ~200 e ~400 passi); in beta l'ESS passa da 0.23-0.34 a 0.41-0.58; in kappa quasi nessun guadagno (stout e residual uguali entro gli errori); la parte fermionica del lavoro degli strati è al più l'1.2% della varianza del lavoro.
- **`wip/rex` integrato** (724f12d, b229c3b): kernel fusi nel driver REX a processo singolo, `--start-repeat`, `--max-run-minutes`, pilota uniforme -> scala ottimale. Corse sulle scale ottimali a 8^4: accettanze piatte, 0.37-0.41 a L_d = 2 (uniforme: da 0.56 a 0.28) e 0.27-0.32 a L_d = 3 (uniforme: da 0.58 a 0.13), stesso costo per passo; placchetta al rung periodico 0.56615(13). I round trip non distinguono le due scale con corse così corte (L_d = 2: 1.44(25)e-3 e 1.42(23)e-3 per passo di walker).
- **Suite intera** (job 66238339, commit REX su f9dd88d): 699 test, 16 saltati, 1 fallimento: un test di `test_fermions_rex_distributed` bloccato fino al limite di 600 s. Rieseguito da solo tre volte sul commit finale passa (job 66239833). Causa sospetta, non dimostrata: `_free_port()` del test rilascia la porta prima che i rank la occupino, con 16 file in parallelo. Resta aperto.
- Guida a Leonardo nel repository: `doc/fermions_leonardo.md`.
- **Profilo dei solve** (5dced0d, dc3b93b; job 66239423 e 66240570; `doc/fermions_solver_profile.md`): i solve sono l'89-93% della traiettoria. Guadagno esatto più grande e più economico: solve della forza da zero a tolleranza 1e-7 più `--precision mixed` (già esistente): 1.42x a 8^4 B = 16, 1.55x a 16^4 B = 1, 2.24x a 16^4 B = 16 (16^4 = configurazione 8^4 replicata 2^4), reversibilità a 1e-14. Serve prima una piccola modifica a `lean_cg` (congelare ogni campione quando converge), non ancora fatta. Hasenbusch: nulla a 8^4, 1.22(11)-1.31(12)x in iterazioni a 16^4 ma senza guadagno in tempo finché i suoi termini non sono fusi. Stima iniziale cronologica 1.06x e non reversibile; deflazione e Schwarz non convengono a questa massa. Sotto 8^4 B = 4 la GPU è dominata dai lanci dei kernel (93% di un'iterazione a B = 1).

Da dove riprendere: (1) O-REX/NEO-REX, altro agente, da `orex_neorex_fermions_plan.md`; (2) questa linea: staggered, clover e RHMC su GPU (mai validati lì; clover e RHMC senza opzione nei driver), poi il congelamento per campione in `lean_cg` con i solve della forza da zero, i due controlli mancanti in `fused.py`, il test instabile del REX distribuito, la fase di pulizia. I flow in kappa restano una cosa da fare, non adesso.

### Seconda parte della notte (5 dicembre, dopo il via dell'utente a ottimizzare e a provare gli staggered)

- **Solve della forza** (155a1a7 ... 0ee61dd): `--force-guess zero`, `--force-tol` e congelamento per replica nel CG (`lean_cg(freeze=True)`, attivo con la partenza da zero), facoltativi; default invariati bit per bit. Una replica in un batch è uguale bit per bit alla stessa replica da sola; reversibilità 3e-15 con tolleranza 1e-7. Su A100, 8^4 B = 16 (tau 1, Omelyan 10x4, 500 traiettorie): 1.232 -> 1.000 -> 0.967 s (zero 1e-7; più precisione mista), cioè 1.23x e 1.27x; 16^4 B = 16: 19.54 -> 14.06 -> 8.95 s (1.39x, 2.18x). Lo 0.861 s del 27 novembre era con altre impostazioni, non ricostruite.
- **Da ricontrollare**: in quella validazione la placchetta è 0.56584(14), 0.56593(11), 0.56601(11) per le tre varianti, 1.4-2.1 sigma sotto 0.56626(14), produzione compresa (codice invariato). Le tre corse partono dalle stesse 16 configurazioni w8f, senza taglio: è uno scarto solo, condiviso. Il REX della stessa notte dà 0.56615(13) al rung periodico. Probabile fluttuazione; chiuderla con una corsa più lunga da partenza indipendente.
  Note (12 Dec): the 8^4 reference was later revised to 0.566053(54) (long run, 64 chains; "Sessione del 5-6 dicembre" below and `doc/fermions.md` §5b); the old 0.56626(14) is 1.1σ high.
- **Hasenbusch sui kernel fusi** (6b3f2fc ... b16f9e7, `fused_hasenbusch.py`, nessun codice CUDA nuovo): un'iterazione di CG 4.48 ms contro 5.5-5.7 non fuso. In tempo non conviene a questa massa: 16^4 B = 16, kappa' = 0.14: 19.83 s contro 19.37 s con dH rms 0.455(17) contro 0.588(22) (1.02-1.11x a parità di dH, 1.02(2)x per traiettoria accettata); 8^4: 0.89(3)x. Rifiuta le opzioni dei solve della forza (il termine di rapporto non ha la partenza da zero). Revisione Fable a lettura: forza, bagno termico e solve corretti; prova con le mutazioni non fatta.
- **Test instabile e `fused.py`** (a34c178, 68355b0): la causa del blocco del 4 dicembre non è ricostruibile dal log; la corsa sulla porta è tolta (`test/test_fermions_spawn.py`, il processo del test tiene il rendezvous; usa un interno di torch) e un blocco futuro stampa gli stack dei rank. Controlli di target e allineamento in `fused.py`, risultati bit per bit uguali.
- **Suite intera sull'insieme** (job 66249783, b16f9e7): 769 test, 0 fallimenti, 0 errori, 20 saltati.
- **Staggered N_f = 4 validati su GPU** (3d39725, 14c8625; `doc/fermions.md` sezione 5e; job 66244589, 66247884, 66251556): a 4^4, beta 5.2, am = 0.1 e 0.05 l'HMC con pseudofermioni (percorsi fast e di riferimento) coincide con un HMC a determinante esatto: placchetta entro 0.02-0.07%, log det entro 0.07-0.18%, condensato entro 0.16-0.43%, tutto entro 1.6 sigma (am = 0.1: esatto 0.53345(14), fast 0.53361(21)). Nessun valore di letteratura usato. Da freddo a 4^4 servono almeno 60 traiettorie di taglio. 8^4: partenze fredda e disordinata d'accordo, P = 0.50211(15). Costo a 8^4 B = 16: 8.7 s per traiettoria contro 1.195 s di Wilson fuso (7x); la forza di gauge non fusa è il 33%: abilitare per gli staggered i kernel di gauge già esistenti è il primo passo economico (stima ~6 s), un operatore staggered fuso porterebbe a ~3 s (stima).

Restano della parte standard: clover e RHMC su GPU (nessuna opzione nei driver); corsa lunga per la placchetta a 8^4; mutazioni su Hasenbusch fuso; `solver_tol`, `action_tol`, `reuse_guess` nella chiave di resume di `main_hmc` e del driver REX; kernel di gauge per gli staggered; partenza da zero nel termine di rapporto di Hasenbusch; merge dei dieci commit di `main`; fase di pulizia. L'utente usa la coda di debug per il progetto NEO-REX SU(3) dal 5 dicembre, 02:00 UK: nessun job fermionico finché non dà il via.

### Terza parte (5 dicembre, 04:05-07:00 UK, dopo il via dell'altra sessione sulla coda di debug)

- **Suite intera sull'ultimo commit** (667ed40, job 66285718): 815 test, 0 fallimenti, 0 errori, 20 saltati. La corsa precedente (66285423) aveva un fallimento: un'asserzione di `test_fermions_fast_action` cercava il vecchio testo del rifiuto del resume, cambiato con le chiavi nuove; corretta l'asserzione (667ed40). Lezione: dopo un cambio a più driver serve la suite intera prima di integrare, non solo i file toccati.
- **Clover validato su GPU** (7860d47 ... 767eb8c; `main_hmc.py --csw`, solo percorso di riferimento; `doc/fermions.md` 5f; job 66271477, 66274769, 66280193, 66283710): contro un HMC a determinante esatto su 4x2^3 (beta 5.6, kappa 0.13): c_sw = 1: 0.60557(17) esatto, 0.60543(22) pseudofermioni; c_sw = 2: 0.61692(12), 0.61686(17); effetto del clover sulla placchetta +0.00414(35) e +0.01549(32). Contro openQCD 2.4.3 a 4^4, kappa 0.135, c_sw = 1: 0.57124(7) openQCD, 0.57083(33) nostro (-1.2 sigma). Convenzioni: termine SW tradizionale di openQCD (isw 0). dH ∝ h^2, reversibilità 1e-14; <exp(-dH)> = 0.9989(5) a 4^4 (2 sigma, da tenere d'occhio). Costo a 8^4 B = 16: 57 s per traiettoria (Wilson sullo stesso percorso e kappa: 27 s). Non fatto: confronto con openQCD a 8^4; percorso veloce, kernel, Hasenbusch, DD, SNF/REX con clover (rifiutati).
- **RHMC N_f = 2 staggered** (9fa0bfc ... 1b01ce7; `main_hmc.py --staggered-flavours 2`; `doc/fermions.md` 5g; job 66271444, 66274469, 66277082, 66280929): a 4^4, beta 5.2 contro un HMC a determinante esatto: am = 0.1 VALIDATO (P 0.45874(15) esatto, 0.45881(26) RHMC; log det +0.4 sigma, condensato -0.6 sigma); am = 0.05 APERTO (0.46516(19) contro 0.46444(30), -2.0 sigma, log det -1.7, condensato +1.6, tutti i gruppi di catene dalla stessa parte): serve circa 4 volte la statistica dell'RHMC prima di dirlo validato o di cercare un errore. Nessun errore trovato in `rhmc.py`/`rational.py`. <exp(-dH)> = 1.00006(15); approssimazioni larghe (1e-7) senza distorsione visibile; limite sull'errore del peso 1.7e-10 a 4^4. `--md-kernels` rifiutato con l'RHMC. Costo 1.4-1.5x l'HMC N_f = 4 di riferimento.
- **Kernel di gauge per gli staggered** (b3569bf ... a0fb449; `--fermions staggered --md-kernels gauge_force,update`, anche in `QCDAction`): 8^4, beta 5.2, B = 16: 8.71 -> 4.88 s (am 0.1, 1.78x), 13.15 -> 9.33 s (am 0.05, 1.41x); i solve sono ora il 94-97%. Da freddo a 8^4 il taglio di 60 traiettorie non basta: usare 100. A am = 0.05 24 passi sono pochi (accettanza 0.75) e la placchetta non era termalizzata: nessun numero.
- **Mutazioni su Hasenbusch fuso e chiavi di resume** (414bdb4, fc04d70, c8e1f8f): 52 mutazioni, 50 reali tutte uccise dopo i test nuovi, 2 equivalenti; nessun errore nel codice. `solver_tol`, tolleranza dell'azione e `reuse_guess` nelle chiavi di resume dei quattro driver; i checkpoint vecchi riprendono dai loro metadati.
- Incidente: due agenti hanno usato `git stash` allo stesso ribasamento e se li sono scambiati (la pila è condivisa tra i worktree); nessuna perdita. Regola in `doc/fermions_leonardo.md`. Tre agenti hanno dichiarato una riga di python sul nodo di login di Leonardo o uno script di sostituzione testo sul Mac, contro le regole.

Restano della parte standard: RHMC a am = 0.05 con più statistica; corsa lunga della placchetta Wilson a 8^4 (rimandata dall'utente); clover sul percorso veloce e confronto con openQCD a 8^4; operatore staggered fuso; partenza da zero nel termine di rapporto di Hasenbusch; merge dei dieci commit di `main`; fase di pulizia (rami `wip/*` su origin, worktree in `ferm_wt/` su Leonardo, `.resume_2026-11-28/`).

### Pulizia del 5 dicembre (mattina, su richiesta dell'utente)

- **`main` (e99cc6c) fuso in `fermions`** (50a231e), senza conflitti. Suite intera sul commit di fusione (job 66301857): 815 test, 1 fallimento, di nuovo `test_fermions_rex_distributed ... test_own_files_only_and_restart_before_first_checkpoint` bloccato; da solo passa (job 66303299, 7 test). Non dipende dalla fusione.
- **Causa del blocco, ora con la prova** (il test stampa gli stack dal 5 dicembre): il rank 1 era fermo in `dist.destroy_process_group()` (`main_rex_fermions_distributed.py`, `finally` di `main`), con gli altri due rank già usciti e nessun client sullo store. È la chiusura del gruppo Gloo quando tutti i rank escono subito con un errore (qui il rifiuto di sovrascrivere una corsa finita), non la porta del rendezvous. Raro (2 suite intere su circa 6). Non corretto: la correzione va nel driver (uscire senza distruggere il gruppo quando si esce per errore prima di aver comunicato), con un test che lo ripete molte volte. Lo stesso schema può esistere nel driver distribuito di pura gauge: da guardare, non toccato.
- Cancellati: i rami `wip/snf` e `wip/rex` su origin, la cartella `.resume_2026-11-28/`, i rami locali di soli strumenti `wip/dd`, `wip/infra-fixtest`, `wip/infra-review`.
- **Leonardo**: i 43 worktree di prova in `ferm_wt/` (4.2 GB) sono rimossi. Gli output delle corse e i log dei job sono in `/leonardo_work/INF26_sft/ecellini/ferm_runs/<tag>/` (3.2 GB, stessi percorsi relativi; log dei test non conservati). In 146 file JSON di metadati il prefisso assoluto `.../ferm_wt/` è stato riscritto in `.../ferm_runs/`, perché `--start-config` fa parte della chiave di resume e le corse partite da un checkpoint non sarebbero più riprendibili (elenco in `ferm_runs/.relocated_files.txt`, nota in `ferm_runs/README.txt`; i `.pt` non sono toccati). I percorsi di default degli script di job puntano a `ferm_runs/`. Regola nuova in `doc/fermions_leonardo.md`: un worktree si rimuove appena i suoi job sono letti.

## Sessione del 5-6 dicembre 2026 (sera e notte)

Stato finale: `fermions` = questo commit su origin, suite intera verde (933 test, job 66396091),
Leonardo `neoqcd_test` allineato, `ferm_wt/` vuoto, uscite in `ferm_runs/` (README aggiornato).
Nessun agente, nessun job, nessun ramo di lavoro pendente.

Metodo standard, dubbi chiusi:
- Placchetta Wilson 8^4: nessuno scarto. Solve veloci 0.566059(62), standard 0.566036(110),
  differenza +0.00002(13); combinato 0.566053(54). Gli errori vecchi (0.00014) erano sottostimati
  di 1.3-1.5 volte: tau_int della placchetta 15-19, su catene corte usare la dispersione delle
  medie di catena e non il solo metodo Gamma.
- Clover 4^4: <exp(-dH)> = 0.99993(25).
- Blocco alla chiusura del REX distribuito: stallo sul GIL in torch 2.0 quando il backend Gloo viene
  distrutto; corretto con `destroy_process_group(device)` (9/273 blocchi prima, 0/330 dopo), stessa
  correzione in `main_pg_fermions.py`. I driver di pura gauge hanno la chiusura normale (esposti
  solo su CPU/Gloo): segnalato, non toccati.
- RHMC am = 0.05: resta -2.35 sigma (0.46454(16) contro 0.46497(8)), ma una revisione in sola
  lettura e i test esatti densi a 4^4 (`test_fermions_rhmc_exact4d.py`, accordo 1e-10..1e-14) non
  trovano difetti. Trattato come fluttuazione, riserva scritta in doc 5g. Circa 8 job per 4 sigma.

O-REX con fermioni (doc 5h, 5j; note per Roberto in `doc/fermions_orex_block_update_notes.pdf`):
- Decomposizione det D = det D_Lambda det D_rest det R per un blocco attorno al difetto
  (`defect_block.py`). Il rumore del termine di Schur dipende dal margine tra link mossi e bordo
  del blocco, non dal volume: uno strato in piu' lo divide per 6-13. A 16^4 il blocco 10^4 con
  margine 4 muove tutti i 104 link che dipendono da c con Var W_Schur 0.06-0.11.
- Driver `main/main_orex_fermions.py`: opzione 1 (Schur una volta nel lavoro, phi = R(U_0) eta) e
  opzione 2 (accetta/rifiuta con Schur a ogni update). Piloti: 8^4 accettazione swap 0.39-0.40
  (REX) -> 0.49-0.52 (K=4) -> 0.52-0.57 (K=8); 16^4 0.36 -> 0.505(30) / 0.529(42) a K=4.
  Nessuna delle due opzioni e' chiaramente migliore. Limite attuale: gli update di blocco applicano
  l'operatore su tutto il reticolo (a 16^4 4.0 s su 4.2 s per tentativo): serve un kernel sul solo
  blocco prima di parlare di guadagno netto. Nessun confronto in C x tau_int(Q^2) (piloti corti).
- Ensemble 16^4 (16 catene, 301 traiettorie da 8^4 replicato): termalizzato nella placchetta
  (0.564978(32)), senza storia della carica topologica; tr S(y;y) cambia di 2.6 sigma tra le
  traiettorie 175 e 301, quindi forse non ancora nei fermioni.
  Note (12 Dec): the 16^4 reference was later revised to 0.564898(37) (chains continued to
  trajectory 503, trajectories 150-503), and the c = 1 gaps against 0.564978(32) were closed as a
  fluctuation (`doc/fermions.md` §5j, "Full ladder from c = 0 to 1").

Osservabili (doc 5i, `mesons.py`): a 16^4, beta 5.6, kappa 0.153, massa PCAC nuda 0.1495(10),
massa efficace del pione ancora in discesa a meta' reticolo, a m_pi <= 0.72: quark pesanti.

Velocita' del solver (`doc/fermions_solver_profile.md` sezioni 8-9), tutto facoltativo:
- Kernel (`--cg-kernel iter12_c3`, `fused_cg.py`): una chiamata per iterazione, link a 12 reali.
- Algoritmi: nessun metodo di Krylov batte il CG attuale a queste masse (BiCGStab, CR, GCR,
  SAP+GCR 0.13-0.62x; deflazione non costruita, stima massima 1.34x). Il guadagno e' la tolleranza
  della forza: `--force-tol 1e-5` (ginocchio misurato), piu' `--solver rucg` (aggiornamenti
  affidabili, reversibilita' 14 volte migliore a 16^4).
- Insieme, misurato nello stesso job (B16, s per traiettoria): 8^4 0.930 -> 0.595 (1.56x),
  16^4 8.04 -> 5.04 (1.60x). Decisioni di accettazione identiche. Placchetta 8^4 a tolleranza 1e-5:
  0.566119(53).

Aperto:
- Kernel per l'update sul solo blocco (O-REX), poi corse vere O-REX contro REX e NEO-REX con i flow.
- Due punti non capiti della misura di Schur (doc 5h): Var W_Schur che scende con n_step a 16^4
  con blocco 6^4 e margine 3 (3.5 sigma); un'accettazione al primo update a 2.3 sigma.
- Topologia e termalizzazione fermionica dell'ensemble a 16^4.
- Pura gauge, da verificare dall'utente: `Defect.protocol_patch_mask(0)` contiene 68 dei 104 link
  che dipendono da c, contro la sua docstring (probabile scarto di uno strato temporale).
- Operatore staggered fuso, clover sul percorso veloce, RHMC con i kernel; pulizia del codice
  (liste del 14 e 20 novembre); N_f = 2+1.
