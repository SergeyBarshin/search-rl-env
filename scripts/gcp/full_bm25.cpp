// SQLite supplies only the unicode61 tokenizer. All postings and ranking are native.
#include <sqlite3.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
using namespace std;

struct Posting {
    uint32_t last = 0, freq = 0, count = 0;
    vector<uint8_t> data;
    void append(uint32_t value) {
        while (value >= 128) {
            data.push_back(128 | (value & 127));
            value >>= 7;
        }
        data.push_back(value);
    }
    void add(uint32_t id) {
        if (last != id) {
            if (last) append(freq);
            append(id - last);
            freq = 0;
            last = id;
            ++count;
        }
        ++freq;
    }
    static uint32_t read(const uint8_t*& p) {
        uint32_t value = 0;
        for (int shift = 0;; shift += 7) {
            uint8_t byte = *p++;
            value |= (byte & 127u) << shift;
            if (byte < 128) return value;
        }
    }
};

struct Index {
    sqlite3* db = nullptr;
    fts5_tokenizer tokenizer{};
    Fts5Tokenizer* instance = nullptr;
    unordered_map<string, Posting> words;
    vector<uint32_t> lengths{0};
    vector<string> keys{""};
    uint64_t total = 0;
    Index() {
        fts5_api* api = nullptr;
        sqlite3_stmt* statement = nullptr;
        void* context = nullptr;
        if (sqlite3_open(":memory:", &db) ||
            sqlite3_prepare_v2(db, "SELECT fts5(?1)", -1, &statement, nullptr) ||
            sqlite3_bind_pointer(statement, 1, &api, "fts5_api_ptr", nullptr) ||
            sqlite3_step(statement) != SQLITE_ROW || sqlite3_finalize(statement) || !api ||
            api->xFindTokenizer(api, "unicode61", &context, &tokenizer) ||
            tokenizer.xCreate(context, nullptr, 0, &instance))
            throw runtime_error("unicode61 unavailable");
    }
    ~Index() {
        tokenizer.xDelete(instance);
        sqlite3_close(db);
    }
    static int record(void* ptr, int, const char* text, int n, int, int) {
        auto& self = *static_cast<Index*>(ptr);
        self.words[string(text, n)].add(self.lengths.size()-1);
        ++self.lengths.back();
        ++self.total;
        return 0;
    }
    struct Query {
        Index* index;
        vector<double> scores;
    };
    static int score(void* ptr, int, const char* text, int len, int, int) {
        auto& q = *static_cast<Query*>(ptr);
        auto& self = *q.index;
        auto found = self.words.find(string(text, len));
        if (found == self.words.end()) return 0;
        auto& posting = found->second;
        double n = self.lengths.size()-1;
        double avg = self.total / n;
        double idf = log((n-posting.count+0.5)/(posting.count+0.5));
        if (idf <= 0) idf = 1e-6;
        auto p = posting.data.cbegin();
        const uint8_t* cursor = &*p;
        uint32_t row = 0;
        for (uint32_t i = 1; i <= posting.count; ++i) {
            row += Posting::read(cursor);
            double f = i == posting.count ? posting.freq : Posting::read(cursor);
            q.scores[row] += idf * ((f * 2.2)/(f + 1.2*(0.25 + 0.75*self.lengths[row]/avg)));
        }
        return 0;
    }
};

extern "C" Index* create_index() {
    try { return new Index(); } catch (...) { return nullptr; }
}
extern "C" void drop_index(Index* index) { delete index; }

extern "C" int add(Index* index, const char* key, const char* text, int n) {
    index->keys.emplace_back(key);
    index->lengths.push_back(0);
    return index->tokenizer.xTokenize(index->instance, index, FTS5_TOKENIZE_DOCUMENT, text, n, Index::record);
}

extern "C" int query(Index* index, const char* text, int n, int* output) {
    Index::Query q{index, vector<double>(index->lengths.size())};
    if (index->tokenizer.xTokenize(index->instance, &q, FTS5_TOKENIZE_QUERY, text, n, Index::score))
        return -1;
    vector<int> rows;
    for (size_t i = 1; i < q.scores.size(); ++i)
        if (q.scores[i] > 0) rows.push_back(i);
    size_t count = min<size_t>(rows.size(),100);
    partial_sort(rows.begin(),rows.begin()+count,rows.end(),[&](int a, int b) {
        return q.scores[a] == q.scores[b] ? index->keys[a] < index->keys[b] : q.scores[a] > q.scores[b];
    });
    copy_n(rows.begin(),count,output);
    return count;
}
