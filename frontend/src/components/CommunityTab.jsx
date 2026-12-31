import BenchmarkShareSection from "./settings/BenchmarkShareSection";
import { useI18n } from "../i18n/I18nContext";

// Dedicated tab for the opt-in community benchmark sharing. Kept out of
// Models → Storage so it is discoverable: sharing is a deliberate action,
// and the report preview + GitHub submission live here.
export default function CommunityTab() {
  const { t } = useI18n();
  return (
    <div style={{ maxWidth: 880, margin: "0 auto", padding: "28px 20px 40px" }}>
      <section className="params-section">
        <h2>{t("settings.section.benchShareTitle")}</h2>
        <p className="params-section-desc">{t("settings.section.benchShareDesc")}</p>
        <BenchmarkShareSection />
        <p className="params-hint" style={{ marginTop: 18 }}>
          <a
            href="https://www.diffusionbear.com/leaderboard.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            {t("settings.benchShare.viewLeaderboard")}
          </a>
        </p>
      </section>
    </div>
  );
}
