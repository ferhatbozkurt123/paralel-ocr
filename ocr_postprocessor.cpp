#include "ocr_postprocessor.h"
#include <algorithm>
#include <cmath>
#include <iostream>

BKTree::BKTree() : root(nullptr) {}

int BKTree::levenshteinDistance(const std::string& s1, const std::string& s2) {
    int len1 = s1.length();
    int len2 = s2.length();

    std::vector<std::vector<int>> dp(len1 + 1, std::vector<int>(len2 + 1));

    for (int i = 0; i <= len1; ++i) dp[i][0] = i;
    for (int j = 0; j <= len2; ++j) dp[0][j] = j;

    for (int i = 1; i <= len1; ++i) {
        for (int j = 1; j <= len2; ++j) {
            int cost = (s1[i - 1] == s2[j - 1]) ? 0 : 1;
            dp[i][j] = std::min({
                dp[i - 1][j] + 1,      // Deletion
                dp[i][j - 1] + 1,      // Insertion
                dp[i - 1][j - 1] + cost // Substitution
            });
        }
    }
    return dp[len1][len2];
}

void BKTree::insert(const std::string& word) {
    if (word.empty()) return;
    if (!root) {
        root = std::make_shared<BKNode>(word);
        return;
    }
    insertHelper(root, word);
}

void BKTree::insertHelper(std::shared_ptr<BKNode>& node, const std::string& word) {
    int dist = levenshteinDistance(node->word, word);
    if (dist == 0) return; // Kelime zaten ağaçta var

    if (node->children.find(dist) == node->children.end()) {
        node->children[dist] = std::make_shared<BKNode>(word);
    } else {
        insertHelper(node->children[dist], word);
    }
}

std::vector<std::string> BKTree::search(const std::string& query, int maxDistance) {
    std::vector<std::string> results;
    if (!root || query.empty()) return results;
    searchHelper(root, query, maxDistance, results);
    return results;
}

void BKTree::searchHelper(
    const std::shared_ptr<BKNode>& node, 
    const std::string& query, 
    int maxDistance, 
    std::vector<std::string>& results
) {
    int dist = levenshteinDistance(node->word, query);

    if (dist <= maxDistance) {
        results.push_back(node->word);
    }

    // BK-Tree arama budama kuralı: Sadece [dist - maxDistance, dist + maxDistance]
    // aralığındaki dallara dallanılır.
    int minLimit = dist - maxDistance;
    int maxLimit = dist + maxDistance;

    for (auto const& [d, child] : node->children) {
        if (d >= minLimit && d <= maxLimit) {
            searchHelper(child, query, maxDistance, results);
        }
    }
}

// -------------------------------------------------------------
// OcrPostprocessor Sınıfı
// -------------------------------------------------------------

OcrPostprocessor::OcrPostprocessor() {
    loadAcademicDictionary();
}

void OcrPostprocessor::addWordToDictionary(const std::string& word) {
    std::string clean = word;
    // Küçük harfe dönüştür
    std::transform(clean.begin(), clean.end(), clean.begin(), ::toupper);
    dictionaryTree.insert(clean);
}

std::string OcrPostprocessor::correctWord(const std::string& rawWord, int maxTolerance) {
    std::string clean = rawWord;
    std::transform(clean.begin(), clean.end(), clean.begin(), ::toupper);

    // Ağaçta arayalım
    std::vector<std::string> matches = dictionaryTree.search(clean, maxTolerance);
    
    if (matches.empty()) {
        return rawWord; // Eşleşme yoksa orijinali koru
    }

    // En yakın olanı bulalım
    std::string bestMatch = matches[0];
    int minDist = BKTree::levenshteinDistance(clean, bestMatch);

    for (const auto& match : matches) {
        int d = BKTree::levenshteinDistance(clean, match);
        if (d < minDist) {
            minDist = d;
            bestMatch = match;
        }
    }

    return bestMatch;
}

void OcrPostprocessor::loadAcademicDictionary() {
    std::vector<std::string> academicWords = {
        "PARALLEL", "COMPUTING", "ALGORITHM", "BINARIZATION", "SEGMENTATION",
        "CUDA", "GRAPHICS", "PROCESSOR", "HYBRID", "OPTIMIZATION", "THREADS",
        "COMPUTATION", "IMAGE", "PROCESSING", "SPEEDUP", "SEQUENTIAL", "INTEGRAL",
        "HISTOGRAM", "THRESHOLD", "SAUVOLA", "NIBLACK", "MEDIAN", "GAUSSIAN",
        "CHARACTERS", "RECOGNITION", "TEMPLATES", "DICTIONARY", "BOUNDING"
    };

    for (const auto& word : academicWords) {
        addWordToDictionary(word);
    }
    std::cout << "[POSTPROCESSOR] BK-Tree Sözlüğü yüklendi. " << academicWords.size() << " adet kelime indekslendi.\n";
}
