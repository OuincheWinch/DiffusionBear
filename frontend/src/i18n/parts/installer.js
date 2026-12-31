// ModelInstaller.jsx. Written in English, so the literal is the `en` value and
// fr/de/it are translations of it.
//
// Reused from strings.js rather than redefined: app.retry ("Retry"), app.cancel
// ("Cancel"). `task.status_text` and the "MB" / "MB/s" units come from the
// backend or are unit symbols -- not translated.
export const installerStrings = {
  "installer.tagWeights": { fr: "poids", en: "weights", de: "Gewichte", it: "pesi" },
  "installer.statusInstalled": {
    fr: "Installé",
    en: "Installed",
    de: "Installiert",
    it: "Installato",
  },
  // Classed model-download failures (backend error_class). These must stay generic:
  // the weights repo is private BEFORE release only, so the copy must never say so.
  "installer.downloadError.unavailable": {
    fr: "Les poids du modèle sont momentanément indisponibles. Réessayez plus tard.",
    en: "The model weights are temporarily unavailable. Try again later.",
    de: "Die Modellgewichte sind vorübergehend nicht verfügbar. Versuchen Sie es später erneut.",
    it: "I pesi del modello sono temporaneamente non disponibili. Riprova più tardi.",
  },
  "installer.downloadError.network": {
    fr: "Connexion impossible. Vérifiez votre connexion puis réessayez — le téléchargement reprend où il s'est arrêté.",
    en: "Couldn't connect. Check your connection, then Retry — the download resumes where it stopped.",
    de: "Verbindung fehlgeschlagen. Prüfen Sie Ihre Verbindung und versuchen Sie es erneut — der Download wird fortgesetzt, wo er aufgehört hat.",
    it: "Impossibile connettersi. Controlla la connessione e riprova — il download riprende da dove si è interrotto.",
  },
  "installer.downloadError.disk": {
    fr: "Espace disque insuffisant ou dossier non inscriptible. Libérez de l'espace ou corrigez les permissions du dossier, puis réessayez.",
    en: "Not enough disk space or the folder isn't writable. Free some space or fix the folder's permissions, then Retry.",
    de: "Nicht genügend Speicherplatz oder der Ordner ist nicht beschreibbar. Schaffen Sie Platz oder korrigieren Sie die Ordnerberechtigungen, und versuchen Sie es erneut.",
    it: "Spazio su disco insufficiente o cartella non scrivibile. Libera spazio o correggi i permessi della cartella, quindi riprova.",
  },
  "installer.downloadError.unknown": {
    fr: "Le téléchargement a échoué. Réessayez — les fichiers déjà téléchargés sont conservés.",
    en: "The download failed. Retry — already downloaded files are kept.",
    de: "Der Download ist fehlgeschlagen. Erneut versuchen — bereits heruntergeladene Dateien bleiben erhalten.",
    it: "Il download non è riuscito. Riprova — i file già scaricati vengono conservati.",
  },
  "installer.statusFailed": {
    fr: "Échec du téléchargement",
    en: "Download failed",
    de: "Download fehlgeschlagen",
    it: "Download non riuscito",
  },
  "installer.statusCancelled": {
    fr: "Téléchargement annulé",
    en: "Download cancelled",
    de: "Download abgebrochen",
    it: "Download annullato",
  },
  "installer.details": {
    fr: "Détails",
    en: "Details",
    de: "Details",
    it: "Dettagli",
  },
  "installer.statusDownloading": {
    fr: "Téléchargement…",
    en: "Downloading…",
    de: "Wird geladen…",
    it: "Download…",
  },
  "installer.updateAvailable": {
    fr: "Mise à jour disponible : encodeur préquantifié",
    en: "Update available: prequantized text encoder",
    de: "Update verfügbar: vorquantisierter Textencoder",
    it: "Aggiornamento disponibile: text encoder prequantizzato",
  },
  "installer.upgradeBtn": {
    fr: "Mettre à jour",
    en: "Upgrade",
    de: "Aktualisieren",
    it: "Aggiorna",
  },
  "installer.statusNotInstalled": {
    fr: "Non installé — téléchargez d'abord les poids",
    en: "Not installed — download weights first",
    de: "Nicht installiert – Gewichte zuerst herunterladen",
    it: "Non installato — scarica prima i pesi",
  },
  "installer.statusLocalOnly": {
    fr: "Non installé — modèle local",
    en: "Not installed — local model",
    de: "Nicht installiert – lokales Modell",
    it: "Non installato — modello locale",
  },
  "installer.selectFolderBtn": {
    fr: "Choisir dossier…",
    en: "Select folder…",
    de: "Ordner wählen…",
    it: "Seleziona cartella…",
  },
  "installer.downloadOnCivitai": {
    fr: "Télécharger sur Civitai",
    en: "Download on Civitai",
    de: "Auf Civitai herunterladen",
    it: "Scarica su Civitai",
  },
  "installer.startingBtn": {
    fr: "Démarrage…",
    en: "Starting…",
    de: "Wird gestartet…",
    it: "Avvio…",
  },
  "installer.downloadBtn": {
    fr: "Télécharger",
    en: "Download",
    de: "Herunterladen",
    it: "Scarica",
  },
  "installer.retryBtn": {
    fr: "Reprendre",
    en: "Retry",
    de: "Erneut versuchen",
    it: "Riprova",
  },
  "installer.localBtn": {
    fr: "Local…",
    en: "Local…",
    de: "Lokal…",
    it: "Locale…",
  },
  "installer.localBtnTitle": {
    fr: "Installer depuis un dossier déjà présent sur le disque (cache HF ou local)",
    en: "Install from a folder already on disk (HF cache or local)",
    de: "Aus einem bereits auf der Festplatte vorhandenen Ordner installieren (HF-Cache oder lokal)",
    it: "Installa da una cartella già presente sul disco (cache HF o locale)",
  },
  "installer.pathRequired": {
    fr: "Choisissez un dépôt en cache ou saisissez le chemin d'un dossier",
    en: "Choose a cached repo or enter a folder path",
    de: "Wählen Sie ein zwischengespeichertes Repository oder geben Sie einen Ordnerpfad ein",
    it: "Scegli un repository in cache o inserisci il percorso di una cartella",
  },
  "installer.localHint": {
    fr: "Installer depuis une copie déjà présente sur votre disque — rien n'est téléchargé ni copié ; le modèle se charge directement depuis le dossier.",
    en: "Install from a copy already on your disk — nothing is downloaded or copied; the model loads directly from the folder.",
    de: "Aus einer bereits auf Ihrer Festplatte vorhandenen Kopie installieren — es wird nichts heruntergeladen oder kopiert; das Modell lädt direkt aus dem Ordner.",
    it: "Installa da una copia già presente sul tuo disco — non viene scaricato né copiato nulla; il modello si carica direttamente dalla cartella.",
  },
  "installer.scanningCache": {
    fr: "Analyse du cache Hugging Face…",
    en: "Scanning Hugging Face cache…",
    de: "Hugging-Face-Cache wird durchsucht…",
    it: "Analisi della cache Hugging Face…",
  },
  "installer.pickCachedRepo": {
    fr: "— choisir un dépôt Hugging Face en cache —",
    en: "— pick a cached Hugging Face repo —",
    de: "— zwischengespeichertes Hugging-Face-Repository wählen —",
    it: "— scegli un repository Hugging Face in cache —",
  },
  "installer.noCachedRepo": {
    fr: "— aucun dépôt en cache trouvé —",
    en: "— no cached repos found —",
    de: "— keine zwischengespeicherten Repositories gefunden —",
    it: "— nessun repository in cache trovato —",
  },
  // The path shape after the slash is a literal a user types, so it stays
  // ASCII in every language; only the prose around it moves.
  "installer.pathPlaceholder": {
    fr: "…ou /chemin/vers/le/dossier/modele (ou un dossier de cache HF models--org--name)",
    en: "…or /path/to/model/folder (or an HF cache models--org--name dir)",
    de: "…oder /pfad/zum/modellordner (oder ein HF-Cache-Verzeichnis models--org--name)",
    it: "…oppure /percorso/della/cartella/modello (oppure una dir della cache HF models--org--name)",
  },
  "installer.installingBtn": {
    fr: "Installation…",
    en: "Installing…",
    de: "Wird installiert…",
    it: "Installazione…",
  },
  "installer.installLocalBtn": {
    fr: "Installer en local",
    en: "Install from local",
    de: "Lokal installieren",
    it: "Installa da locale",
  },
  "installer.recommendedSuffix": {
    fr: " (recommandé)",
    en: " (recommended)",
    de: " (empfohlen)",
    it: " (consigliato)",
  },
};

export default installerStrings;
