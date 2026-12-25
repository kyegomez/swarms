# Berkontribusi pada Swarms

<div align="left">
  <a href="https://swarms.world">
    <img src="https://github.com/kyegomez/swarms/blob/master/images/new_logo.png" style="margin: 15px; max-width: 500px" width="50%" alt="Swarms Logo">
  </a>
</div>

<p align="left">
  <em>Framework Orkestrasi Multi-Agen Kelas Enterprise yang Siap Produksi</em>
</p>

Swarms memudahkan orkestrasi agen untuk mengotomatiskan pekerjaan di dunia nyata. Kontribusi dalam segala ukuran disambut — cara tercepat untuk masuk adalah `good first issue`.

| Tempat membantu | Seperti apa bentuknya |
|---|---|
| Pengujian | Mencakup kode yang ada di `swarms/`, menambahkan kasus tepi dan pengujian integrasi |
| Dokumentasi | Memperbaiki docstring, menambahkan contoh ke `examples/`, memperluas `docs/` |
| Arsitektur swarm | Metode orkestrasi multi-agen baru di `swarms/structs/` |
| Agen | Agen khusus baru atau yang ditingkatkan (keuangan, medis, kode, riset) |
| Pembersihan | Menghapus kode mati, menghapus implementasi duplikat, menyederhanakan fungsi |
| Performa | Eksekusi swarm yang lebih cepat dan lebih murah |

- [Issue Pertama yang Baik](https://github.com/kyegomez/swarms/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22) · [Papan Kontribusi](https://github.com/users/kyegomez/projects/1)

---

## Penyiapan

```bash
git clone https://github.com/kyegomez/swarms.git
cd swarms
pip install -e .          # or: uv pip install -e .
```

Buat `.env` di root proyek:

```bash
OPENAI_API_KEY=""
ANTHROPIC_API_KEY=""
GROQ_API_KEY=""
WORKSPACE_DIR="agent_workspace"
```

[Dokumentasi penyiapan lingkungan →](https://docs.swarms.world/environment-setup)

**Struktur**: `swarms/agents/` (agen) · `swarms/structs/` (swarm + alur kerja) · `swarms/tools/` · `swarms/prompts/` · `swarms/utils/` · `examples/` · `tests/` (mencerminkan `swarms/`) · `docs/`

---

## Melaporkan Issue

Cari issue yang ada terlebih dahulu. Jika baru, buka [Laporan Bug](https://github.com/kyegomez/swarms/issues/new?template=bug_report.md) atau [Permintaan Fitur](https://github.com/kyegomez/swarms/issues/new?template=feature_request.md) dengan judul yang ringkas, langkah reproduksi, perilaku yang diharapkan vs. aktual, dan log. Beri label yang sesuai.

---

## Pesan Git WARP

Setiap pesan commit, judul PR, dan judul issue di repositori ini harus menggunakan singkatan WARP (Warp Speed Protocol). Ini berlaku untuk manusia maupun agen AI.

```
[TYPE][Function/FileName][Short Description]
```

- `TYPE`: jenis perubahannya, dalam huruf kapital, misalnya `FEAT`, `FIX`, `DOCS`, `REFACTOR`, `TEST`, `CHORE`.
- `Function/FileName`: fungsi, kelas, modul, atau file yang menjadi subjek perubahan.
- `Short Description`: satu baris, imperatif, menyebutkan apa yang berubah.

```
[FIX][Agent._run][Raise AgentLLMError after retry exhaustion]
[FEAT][MCPDeployer][Serve several agents as separate tools]
[DOCS][README][Add the MCPDeployer section]
```

Spesifikasi lengkapnya, dengan daftar tipe, aturan validasi, dan contoh, adalah [WARP Git Message Skill](https://swarms.world/prompt/32d1e7b4-34da-4035-bc05-d18f8e71a2f1) di marketplace Swarms. Agen dapat memuatnya langsung; manusia dapat membacanya.

Issue dan PR yang tidak mengikuti WARP ditriase setelah yang mengikutinya, jadi harapkan penundaan peninjauan dan merge jika WARP tidak digunakan.

---

## Pull Request

```bash
git checkout -b fix/short-description
# make the change, add a test
pytest tests/
git commit -am "[FIX][Y][Fix X]"
git push origin fix/short-description
```

Lalu buka PR terhadap `master` dengan judul WARP, jelaskan masalah yang diselesaikannya, dan tautkan issue tersebut (`Fixes #1234`).

### Jaga PR tetap singkat dan sederhana

Kapasitas peninjauan adalah hambatannya. Ukuran PR adalah faktor terbesar dalam seberapa cepat pekerjaan Anda merge — PR kecil yang jelas merge dalam hitungan jam; PR besar dapat tertahan selama berminggu-minggu.

**Ruang lingkup**

- Satu PR, satu perubahan: satu perbaikan bug, satu fitur, atau satu refactor. Menemukan masalah kedua? Buka PR kedua.
- Semakin sedikit file, semakin baik. **PR multi-file membutuhkan waktu peninjauan yang jauh lebih lama** — peninjau harus memahami seluruh perubahan sekaligus.
- Bagi pekerjaan besar menjadi rangkaian PR kecil yang masing-masing berdiri sendiri dan masing-masing membuat codebase tetap berfungsi.
- Tanpa perubahan sambil lalu: jangan mencampur pemformatan ulang, penggantian nama, peningkatan dependensi, atau pembersihan tak terkait ke dalam PR fungsional.
- Jangan memformat ulang file yang Anda edit. Ubah hanya baris yang perlu Anda ubah; perubahan whitespace menyembunyikan perbaikan sebenarnya.

**Ukuran**

| Diff | Harapan |
|---|---|
| < ~100 baris | Ideal — ditinjau dengan cepat |
| 100–300 baris | Baik jika merupakan satu perubahan yang koheren |
| > ~300 baris | Peninjauan lambat, atau permintaan untuk membaginya |
| Banyak file tak terkait | Kemungkinan diminta untuk membaginya sebelum peninjauan |

**Kode**

- Perubahan terkecil yang memperbaiki masalah. Jangan menulis ulang kode yang kebetulan berada di dekat Anda.
- Gunakan kembali yang sudah ada alih-alih menambahkan implementasi paralel.
- Tanpa abstraksi spekulatif — tanpa opsi atau hook untuk kasus yang tidak diminta siapa pun.
- Tanpa dependensi baru kecuali tidak dapat dihindari; justifikasi dependensi tersebut dalam deskripsi.
- Hapus kode mati alih-alih mendepresiasinya, dalam PR tersendiri.

**Sebelum membuka**

- [ ] Diff hanya berisi perubahan yang terkait dengan tujuan yang dinyatakan
- [ ] Tidak ada blok komentar besar atau kode yang dikomentari
- [ ] Pengujian ditambahkan; `pytest tests/` lulus
- [ ] `black` / `flake8` bersih, tanpa pemformatan ulang tak terkait
- [ ] Deskripsi menjelaskan masalah dan menautkan issue

PR kecil yang terfokus merge lebih cepat daripada PR besar — bahkan ketika PR besar tersebut merupakan pekerjaan yang lebih baik.

---

## Standar Pengodean

- **Anotasi tipe** pada setiap fungsi dan metode.
- **Docstring** pada setiap kelas, fungsi, dan metode publik ([gaya Google](http://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) atau [NumPy](https://numpydoc.readthedocs.io/en/latest/format.html)): deskripsi, `Args`, `Returns`, `Raises`.
- **Pengujian** untuk setiap fitur dan perbaikan bug, di `tests/` yang mencerminkan `swarms/`. Jalankan dengan `pytest tests/`.
- **Gaya**: PEP 8, ditegakkan dengan `black` dan `flake8`. Sesuaikan dengan kode di sekitarnya.
- **Dokumentasi**: perbarui `docs/` ketika Anda mengubah API publik.

### Komentar

Tulis kode yang menjelaskan dirinya sendiri; komentari hanya apa yang tidak dapat dijelaskannya.

- **Tanpa blok komentar multi-baris** — tanpa banner, pemisah bagian, seni ASCII, atau penjelasan multi-paragraf. Penjelasan termasuk dalam docstring.
- Satu baris singkat untuk keputusan yang tidak jelas adalah ukuran yang tepat.
- Tanpa kode yang dikomentari — riwayat git menyimpannya.
- Jangan mengulang kode (`# loop over agents` di atas loop `for`).

```python
# Buruk — blok yang mengulang kode dan menjadi basi
# ------------------------------------------------------------
# Fungsi ini mengambil daftar agen dan menjalankan masing-masing
# terhadap tugas yang diberikan, mengumpulkan hasil ke dalam
# daftar yang kemudian dikembalikan kepada pemanggil.
# ------------------------------------------------------------
def run_all(agents: List[Agent], task: str) -> List[str]:
    return [agent.run(task) for agent in agents]

# Baik — docstring untuk kontraknya, komentar hanya untuk kejutannya
def run_all(agents: List[Agent], task: str) -> List[str]:
    """Jalankan ``task`` pada setiap agen dan kembalikan outputnya secara berurutan."""
    # Berurutan dengan sengaja: agen berbagi klien dengan batas laju.
    return [agent.run(task) for agent in agents]
```

---

## Sumber Daya

| | |
|---|---|
| Dokumentasi | [docs.swarms.world](https://docs.swarms.world) · [Quickstart](https://docs.swarms.world/quickstart) · [Agent API](https://docs.swarms.world/api/agent) |
| Contoh | [examples/](https://github.com/kyegomez/swarms/tree/master/examples) — [single_agent](https://github.com/kyegomez/swarms/tree/master/examples/single_agent), [multi_agent](https://github.com/kyegomez/swarms/tree/master/examples/multi_agent), [tools](https://github.com/kyegomez/swarms/tree/master/examples/tools) |
| Arsitektur | [SequentialWorkflow](https://docs.swarms.world/api/sequential-workflow) · [AgentRearrange](https://docs.swarms.world/api/agent-rearrange) · [MixtureOfAgents](https://docs.swarms.world/api/mixture-of-agents) · [GraphWorkflow](https://docs.swarms.world/api/graph-workflow) · [GroupChat](https://docs.swarms.world/api/group-chat) · [SwarmRouter](https://docs.swarms.world/api/swarm-router) |
| Komunitas | [Discord](https://discord.gg/EamjgSaEQf) · [Twitter](https://twitter.com/kyegomez) · [LinkedIn](https://www.linkedin.com/company/the-swarm-corporation) · [YouTube](https://www.youtube.com/channel/UC9yXyitkbU_WSy7bd_41SqQ) · [Events](https://lu.ma/swarms_calendar) · [Blog](https://medium.com/@kyeg) |
| Onboarding | [Jadwalkan sesi dengan maintainer](https://cal.com/swarms/swarms-onboarding-session) |

Bersikaplah hormat, berikan dan terima umpan balik secara terbuka, dan berkolaborasi. Lihat [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

---

Kontribusi dilisensikan di bawah [Lisensi Apache](LICENSE). Jika Anda menggunakan Swarms dalam riset, kutip melalui [CITATION.cff](./CITATION.cff).

**Selamat berkontribusi! 🚀**
