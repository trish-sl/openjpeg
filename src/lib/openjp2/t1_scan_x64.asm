; Copyright (c) 2026, the OpenJPEG contributors
; All rights reserved.
;
; Redistribution and use in source and binary forms, with or without
; modification, are permitted provided that the following conditions
; are met:
; 1. Redistributions of source code must retain the above copyright
;    notice, this list of conditions and the following disclaimer.
; 2. Redistributions in binary form must reproduce the above copyright
;    notice, this list of conditions and the following disclaimer in the
;    documentation and/or other materials provided with the distribution.
;
; THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
; AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
; IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
; ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
; LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
; CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
; SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
; INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
; CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
; ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
; POSSIBILITY OF SUCH DAMAGE.
;
; Tier-1 decoding of whole code-blocks of up to 64x64 samples and of
; code-block style 0, for x86-64 with AVX2, BMI1, BMI2 and LZCNT, Windows x64
; calling convention (MASM, ml64). t1.c checks the CPU and prepares the state.
; Bit exact with the C code of t1.c and mqc_inl.h.
;
; What each pass visits is computed with bit masks instead of being tested
; sample by sample: the significance, "coded in the significance pass" and
; "already refined" states are bit planes of 64-bit words, each for 16 columns
; of a stripe, in scan order (bit 4 * x + y). So the samples to decode are the
; bits set of a word, taken with TZCNT, and there is no branch to mispredict on
; the samples a pass skips. A sample that becomes significant adds the
; neighbours that follow it to the word of the significance pass.
;
; The MQ decoder keeps A and C in the 16 most significant bits of 64-bit
; registers, with up to 48 bits of the codestream read ahead under C.

; opj_t1_scan_t (t1.c)
S_CTX       equ 0           ; the 19 contexts, as entries of S_T
S_A         equ 160
S_C         equ 168
S_CT        equ 176         ; bits read ahead in C, negative when bits are due
S_BP        equ 184
S_LIMIT     equ 192         ; last bp that 8 bytes can be read after
S_QMASK     equ 200         ; 0FFFF000000000000h
S_DATA      equ 208         ; first row of the stripe
S_ROW       equ 216         ; bytes per row
S_HALF      equ 224         ; poshalf (refinement) or oneplushalf
S_STRIPES   equ 228
S_SPARSE    equ 232         ; 1: rows of data are not a multiple of 16 samples
S_LEFT      equ 236
S_FLAGP     equ 240         ; flags of the first column of the stripe
S_PLANEP    equ 248         ; significance words of the stripe
S_G         equ 256         ; byte offset of the current word in a stripe
S_V         equ 264         ; samples visited in the word
S_NS        equ 272         ; samples that became significant in the word
S_CARRY     equ 280         ; candidates in the first column of the next word, or
                            ; the bits to keep of its runs
S_WDATA     equ 288         ; data of the word
S_XOR       equ 296
S_AGGQ      equ 304         ; qeval / 4 of the run mode context
S_AGGREC    equ 312         ; 2^31 / qeval of it, 0 if its MPS is 1
S_M0        equ 320         ; masks of the stripe (4 words and a null one)
S_M1        equ 384
S_M2        equ 448
S_T         equ 512         ; the 94 states
S_CI        equ 15904       ; 64 x 16 bytes, by bit in the word
S_OFF       equ 1408        ; offset in data of each bit of a word
S_LUTSC     equ 1664        ; sign context * 8 + xor bit
S_LUTZC     equ 1920        ; zero coding context * 8
S_SIG       equ 2176        ; bit planes: 18 stripes of 6 words
P_PI        equ 864         ; offsets from the significance plane
P_MU        equ 1728
P_VALID     equ 2592
P_STRIDE    equ 48
F_STRIDE    equ 528         ; flags: 66 columns of 4 samples per stripe
S_REC       equ 15136       ; S_AGGREC of each state

CI_NORTH    equ 0
CI_SOUTH    equ 4
CI_ADD      equ 8

C_MAG       equ 14 * 8
C_AGG       equ 17 * 8
C_UNI       equ 18 * 8

; Entries of S_T: bits 48 to 63 qeval, bits 32 to 38 the index of the state, bit 16 the MPS, bits 8 to 15 the index of
; the next state after a LPS, bits 0 to 7 after a MPS.
; Flags of a sample, 2 bytes: which neighbours are significant, bits 0 to 3 N, W,
; E, S, bits 4 to 7 NW, NE, SW, SE, then in bits 4 to 7 which of N, W, E, S are
; negative. The first byte gives the zero coding context. It is only written with
; byte stores that don't depend on the sign being decoded, so that the context
; of the next sample doesn't wait for it.

; registers
;   r8 A, r9 C, r10d ct, r12 opj_t1_scan_t, rbx samples left in the word,
;   rsi flags of the word, rdi mask of the word, r13 context, r14 bit in the word,
;   rax rcx rdx rbp r11 r15 temporaries

SCAN_CONST segment align(64) readonly 'CONST'
row_bits    dd 000000001h, 000000010h, 000000100h, 000001000h, 000010000h, 000100000h, 001000000h, 010000000h
            dd 000000002h, 000000020h, 000000200h, 000002000h, 000020000h, 000200000h, 002000000h, 020000000h
            dd 000000004h, 000000040h, 000000400h, 000004000h, 000040000h, 000400000h, 004000000h, 040000000h
            dd 000000008h, 000000080h, 000000800h, 000008000h, 000080000h, 000800000h, 008000000h, 080000000h
rows_012    dq 4 dup (07777777777777777h)
rows_123    dq 4 dup (0EEEEEEEEEEEEEEEEh)
row_0       dq 4 dup (01111111111111111h)
row_3       dq 4 dup (08888888888888888h)
SCAN_CONST ends

.code

; Reads bytes ahead into C, called when ct is negative. As opj_mqc_bytein()
; for each byte, except that the byte after a 0xFF that carries into it is left
; until its bits are due, for the comparisons with C to be the same meanwhile.
; clobbers rax, rcx, rdx, r15
align 16
mq_refill:
    mov     r15, qword ptr [r12 + S_BP]
    cmp     r15, qword ptr [r12 + S_LIMIT]
    ja      refill_loop
    cmp     byte ptr [r15], 0FFh
    je      refill_loop
    mov     rax, qword ptr [r15 + 1]
    bswap   rax
    mov     rcx, 0101010101010101h
    mov     rdx, rax
    not     rdx
    sub     rdx, rcx
    and     rdx, rax
    shl     rcx, 7
    test    rdx, rcx                    ; a 0xFF byte among them?
    jnz     refill_loop
    mov     ecx, 48
    sub     ecx, r10d
    mov     edx, ecx
    and     edx, 7
    shr     ecx, 3
    add     r15, rcx
    mov     qword ptr [r12 + S_BP], r15
    shl     ecx, 3                      ; bits read
    mov     r15d, 64
    sub     r15d, ecx
    shrx    rax, rax, r15
    shlx    rax, rax, rdx
    add     r9, rax
    add     r10d, ecx
    ret
refill_loop:
    cmp     r10d, 40
    jg      refill_done
    movzx   eax, byte ptr [r15 + 1]
    mov     ecx, 40
    sub     ecx, r10d
    cmp     byte ptr [r15], 0FFh
    jne     refill_byte
    cmp     eax, 8Fh
    ja      refill_marker
    cmp     eax, 80h
    jb      refill_stuffed
    test    r10d, r10d
    jns     refill_done
refill_stuffed:
    inc     r15
    inc     ecx
    shlx    rax, rax, rcx
    add     r9, rax
    add     r10d, 7
    jmp     refill_loop
refill_marker:
    mov     eax, 0FFh
    shlx    rax, rax, rcx
    add     r9, rax
    add     r10d, 8
    jmp     refill_loop
refill_byte:
    inc     r15
    shlx    rax, rax, rcx
    add     r9, rax
    add     r10d, 8
    jmp     refill_loop
refill_done:
    mov     qword ptr [r12 + S_BP], r15
    ret

; Decodes a decision with the state rax, into ebp. Then rdx is the new state, and
; MQ_RENORM must follow, with r15 kept
; clobbers rax, rcx
MQ_DECODE_STATE macro
    mov     rdx, qword ptr [r12 + S_QMASK]
    and     rdx, rax                    ; qeval
    sub     r8, rdx
    mov     rcx, r9
    sub     rcx, rdx
    cmovnc  r9, rcx                     ; C -= qeval in the MPS interval
    mov     r15, r8
    cmovc   r15, rdx                    ; A = qeval in the LPS one
    sbb     ebp, ebp
    cmp     r8, rdx
    adc     ebp, 0
    movzx   edx, al
    movzx   ecx, ah
    mov     rdx, qword ptr [r12 + rdx * 8 + S_T]
    mov     rcx, qword ptr [r12 + rcx * 8 + S_T]
    and     ebp, 1                      ; 1 if the symbol is the LPS
    cmovnz  rdx, rcx
    test    r15, r15
    cmovs   rdx, rax                    ; same state without renormalization
    shr     eax, 16
    xor     ebp, eax
endm

; Renormalizes A, from r15, and C
; clobbers rax, rcx, rdx, r15
MQ_RENORM macro
    local filled
    lzcnt   rax, r15
    shlx    r8, r15, rax
    shlx    r9, r9, rax
    sub     r10d, eax
    jns     filled
    call    mq_refill
filled:
endm

; Decodes a decision with the context at r12 + r13, into ebp
; clobbers rax, rcx, rdx, r15
MQ_DECODE macro
    mov     rax, qword ptr [r12 + r13]
    MQ_DECODE_STATE
    mov     qword ptr [r12 + r13], rdx
    MQ_RENORM
endm

; The sample r14 becomes significant: updates S_NS and the flags of its neighbours.
; Then r11 = r12 + 16 * r14
; clobbers rax, rcx, rdx
SET_SIGNIFICANT macro
    mov     r13d, r11d
    mov     dword ptr [r12 + S_XOR], r11d
    and     r13d, 0F8h
    lea     r11, [r14 + r14]
    lea     r11, [r12 + r11 * 8]
    lea     rax, [rsi + r14 * 2]
    movsxd  rcx, dword ptr [r11 + S_CI + CI_NORTH]
    movsxd  rdx, dword ptr [r11 + S_CI + CI_SOUTH]
    or      byte ptr [rax + rdx], 01h       ; N of the south neighbour
    or      byte ptr [rax + 8], 02h         ; W of the east one
    or      byte ptr [rax + rdx + 8], 10h   ; NW of the south east one
    or      byte ptr [rax + rcx + 8], 40h   ; SW of the north east one
    or      byte ptr [rax + rdx - 8], 20h   ; NE of the south west one
    or      byte ptr [rax - 8], 04h         ; E of the west one
    or      byte ptr [rax + rcx - 8], 80h   ; SE of the north west one
    or      byte ptr [rax + rcx], 08h       ; S of the north one
    mov     edx, 1
    shlx    rdx, rdx, r14
    or      qword ptr [r12 + S_NS], rdx
endm

; Decodes its sign, writes the sample and tells the sign to the neighbours
; needs r11 of SET_SIGNIFICANT. clobbers rax, rcx, rdx, rbp, r13, r15
DECODE_SIGN macro
    MQ_DECODE
    xor     ebp, dword ptr [r12 + S_XOR]
    and     ebp, 1                      ; 1 if negative
    mov     ecx, ebp
    neg     ecx
    mov     eax, dword ptr [r12 + S_HALF]
    xor     eax, ecx
    add     eax, ebp
    mov     edx, dword ptr [r12 + r14 * 4 + S_OFF]
    add     rdx, qword ptr [r12 + S_WDATA]
    mov     dword ptr [rdx], eax
    lea     rax, [rsi + r14 * 2 + 1]
    movsxd  rcx, dword ptr [r11 + S_CI + CI_NORTH]
    movsxd  rdx, dword ptr [r11 + S_CI + CI_SOUTH]
    shl     ebp, 4
    or      byte ptr [rax + rdx], bpl
    add     ebp, ebp
    or      byte ptr [rax + 8], bpl
    add     ebp, ebp
    or      byte ptr [rax - 8], bpl
    add     ebp, ebp
    or      byte ptr [rax + rcx], bpl
endm

PROLOG macro
    push    rbx
    .pushreg rbx
    push    rbp
    .pushreg rbp
    push    rsi
    .pushreg rsi
    push    rdi
    .pushreg rdi
    push    r12
    .pushreg r12
    push    r13
    .pushreg r13
    push    r14
    .pushreg r14
    push    r15
    .pushreg r15
    sub     rsp, 8
    .allocstack 8
    .endprolog
    mov     r12, rcx
    mov     r8, qword ptr [r12 + S_A]
    mov     r9, qword ptr [r12 + S_C]
    mov     r10d, dword ptr [r12 + S_CT]
    mov     eax, dword ptr [r12 + S_STRIPES]
    mov     dword ptr [r12 + S_LEFT], eax
endm

EPILOG macro
    mov     qword ptr [r12 + S_A], r8
    mov     qword ptr [r12 + S_C], r9
    mov     dword ptr [r12 + S_CT], r10d
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbp
    pop     rbx
    ret
endm

NEXT_STRIPE macro again
    mov     rcx, qword ptr [r12 + S_ROW]
    shl     rcx, 2
    add     qword ptr [r12 + S_DATA], rcx
    add     qword ptr [r12 + S_FLAGP], F_STRIDE
    add     qword ptr [r12 + S_PLANEP], P_STRIDE
    dec     dword ptr [r12 + S_LEFT]
    jnz     again
endm

; dst: the bits that have a significant west or east neighbour in the
; significance words at mem
H_NEIGHBOURS macro dst, tmp, mem
    vmovdqu dst, ymmword ptr [mem]
    vpsrlq  tmp, dst, 4
    vpsllq  dst, dst, 4
    vpor    dst, dst, tmp
    vmovdqu tmp, ymmword ptr [mem - 8]
    vpsrlq  tmp, tmp, 60
    vpor    dst, dst, tmp
    vmovdqu tmp, ymmword ptr [mem + 8]
    vpsllq  tmp, tmp, 60
    vpor    dst, dst, tmp
endm

; ymm0: the bits that have a significant neighbour, ymm1: the significance
; words of the stripe at rax. clobbers ymm2 to ymm4
NEIGHBOURS macro
    H_NEIGHBOURS ymm0, ymm4, rax
    vmovdqu ymm1, ymmword ptr [rax]
    vpor    ymm2, ymm0, ymm1
    vpsllq  ymm3, ymm2, 1
    vpand   ymm3, ymm3, ymmword ptr [rows_123]
    vpor    ymm0, ymm0, ymm3
    vpsrlq  ymm3, ymm2, 1
    vpand   ymm3, ymm3, ymmword ptr [rows_012]
    vpor    ymm0, ymm0, ymm3
    H_NEIGHBOURS ymm2, ymm4, rax - P_STRIDE
    vpor    ymm2, ymm2, ymmword ptr [rax - P_STRIDE]
    vpsrlq  ymm2, ymm2, 3
    vpand   ymm2, ymm2, ymmword ptr [row_0]
    vpor    ymm0, ymm0, ymm2
    H_NEIGHBOURS ymm2, ymm4, rax + P_STRIDE
    vpor    ymm2, ymm2, ymmword ptr [rax + P_STRIDE]
    vpsllq  ymm2, ymm2, 3
    vpand   ymm2, ymm2, ymmword ptr [row_3]
    vpor    ymm0, ymm0, ymm2
endm

; void opj_t1_scan_sigpass_x64(opj_t1_scan_t *s)
opj_t1_scan_sigpass_x64 proc frame
    PROLOG
sig_stripe:
    mov     rax, qword ptr [r12 + S_PLANEP]
    NEIGHBOURS
    vpandn  ymm1, ymm1, ymmword ptr [rax + P_VALID]
    vpand   ymm0, ymm0, ymm1
    vptest  ymm0, ymm0
    jnz     sig_words
    vmovdqu ymmword ptr [rax + P_PI], ymm0
    jmp     sig_next_stripe
sig_words:
    vmovdqu ymmword ptr [r12 + S_M0], ymm0  ; candidates
    vmovdqu ymmword ptr [r12 + S_M1], ymm1  ; insignificant samples
    xor     ecx, ecx
    mov     qword ptr [r12 + S_CARRY], rcx
sig_word:                               ; rcx: offset of the word
    mov     rbx, qword ptr [r12 + rcx + S_M0]
    or      rbx, qword ptr [r12 + S_CARRY]
    mov     qword ptr [r12 + S_G], rcx
    mov     qword ptr [r12 + S_V], rbx
    jz      sig_word_empty
    xor     eax, eax
    mov     qword ptr [r12 + S_NS], rax
    mov     rsi, qword ptr [r12 + S_FLAGP]
    lea     rsi, [rsi + rcx * 8]
    lea     rsi, [rsi + rcx * 8]
    mov     rax, qword ptr [r12 + S_DATA]
    lea     rax, [rax + rcx * 8]
    mov     qword ptr [r12 + S_WDATA], rax
    mov     rdi, qword ptr [r12 + rcx + S_M1]
    align   16
sig_loop:
    tzcnt   r14, rbx
    blsr    rbx, rbx
    movzx   eax, byte ptr [rsi + r14 * 2]
    movzx   r11d, byte ptr [rsi + r14 * 2 + 1]
    movzx   r13d, byte ptr [r12 + rax + S_LUTZC]
    and     eax, 0Fh
    or      r11d, eax
    movzx   r11d, byte ptr [r12 + r11 + S_LUTSC]
    MQ_DECODE
    test    ebp, ebp
    jnz     sig_sign
sig_continue:
    test    rbx, rbx
    jnz     sig_loop
    jmp     sig_word_done
sig_sign:
    SET_SIGNIFICANT
    ; the insignificant neighbours that follow
    mov     rcx, qword ptr [r11 + S_CI + CI_ADD]
    and     rcx, rdi
    or      qword ptr [r12 + S_V], rcx
    or      rbx, rcx
    DECODE_SIGN
    test    rbx, rbx
    jnz     sig_loop
sig_word_done:
    mov     rcx, qword ptr [r12 + S_G]
    mov     rax, qword ptr [r12 + S_PLANEP]
    mov     rdx, qword ptr [r12 + S_V]
    mov     qword ptr [rax + rcx + P_PI], rdx
    mov     rdx, qword ptr [r12 + S_NS]
    or      qword ptr [rax + rcx], rdx
    shr     rdx, 60                     ; neighbours in the next word
    lea     eax, [rdx + rdx]
    or      eax, edx
    shr     edx, 1
    or      eax, edx
    and     eax, 0Fh
    and     rax, qword ptr [r12 + rcx + S_M1 + 8]
    mov     qword ptr [r12 + S_CARRY], rax
    add     ecx, 8
    cmp     ecx, 32
    jb      sig_word
    jmp     sig_next_stripe
sig_word_empty:
    mov     rax, qword ptr [r12 + S_PLANEP]
    mov     qword ptr [rax + rcx + P_PI], rbx
    mov     qword ptr [r12 + S_CARRY], rbx
    add     ecx, 8
    cmp     ecx, 32
    jb      sig_word
sig_next_stripe:
    NEXT_STRIPE sig_stripe
    EPILOG
opj_t1_scan_sigpass_x64 endp

; void opj_t1_scan_refpass_x64(opj_t1_scan_t *s)
opj_t1_scan_refpass_x64 proc frame
    PROLOG
ref_stripe:
    mov     rax, qword ptr [r12 + S_PLANEP]
    vmovdqu ymm5, ymmword ptr [rax + P_PI]
    vpandn  ymm5, ymm5, ymmword ptr [rax]   ; the samples to refine
    vptest  ymm5, ymm5
    jz      ref_next_stripe
    NEIGHBOURS
    vmovdqu ymm1, ymmword ptr [rax + P_MU]
    vpandn  ymm0, ymm1, ymm0
    vmovdqu ymmword ptr [r12 + S_M0], ymm5
    vmovdqu ymmword ptr [r12 + S_M1], ymm0  ; context 1
    vmovdqu ymmword ptr [r12 + S_M2], ymm1  ; context 2
    vpor    ymm1, ymm1, ymm5
    vmovdqu ymmword ptr [rax + P_MU], ymm1
    xor     ecx, ecx
ref_word:
    mov     rbx, qword ptr [r12 + rcx + S_M0]
    test    rbx, rbx
    jz      ref_word_empty
    mov     qword ptr [r12 + S_G], rcx
    mov     rsi, qword ptr [r12 + rcx + S_M1]
    mov     rdi, qword ptr [r12 + rcx + S_M2]
    mov     rax, rsi
    or      rax, rdi
    andn    rax, rax, rbx
    jz      ref_fast                    ; no sample with context 0
    xor     eax, eax
    mov     qword ptr [r12 + S_V], rax
    align   16
ref_loop:
    tzcnt   r14, rbx
    blsr    rbx, rbx
    shrx    rax, rsi, r14
    shrx    rcx, rdi, r14
    and     eax, 1
    and     ecx, 1
    lea     eax, [rax + rcx * 2]
    lea     r13d, [rax * 8 + C_MAG]
    MQ_DECODE
    shlx    rbp, rbp, r14
    or      qword ptr [r12 + S_V], rbp
    test    rbx, rbx
    jnz     ref_loop
ref_word_decoded:
    ; data += (decision ^ (data < 0)) ? poshalf : -poshalf
    mov     rcx, qword ptr [r12 + S_G]
    mov     rdi, qword ptr [r12 + S_DATA]
    lea     rdi, [rdi + rcx * 8]
    cmp     dword ptr [r12 + S_SPARSE], 0
    jne     ref_sparse
    vmovd   xmm5, dword ptr [r12 + S_HALF]
    vpbroadcastd ymm5, xmm5
    mov     rdx, qword ptr [r12 + S_ROW]
    lea     rax, [row_bits]
    mov     ebp, 4
ref_row:
    irp     half, <0, 1>
    vpbroadcastd ymm0, dword ptr [r12 + rcx + S_M0 + 4 * half]
    vpbroadcastd ymm1, dword ptr [r12 + S_V + 4 * half]
    vmovdqa ymm2, ymmword ptr [rax]
    vpand   ymm0, ymm0, ymm2
    vpcmpeqd ymm0, ymm0, ymm2           ; samples refined
    vpandn  ymm1, ymm1, ymm2
    vpcmpeqd ymm1, ymm1, ymm2           ; decisions 0
    vmovdqu ymm2, ymmword ptr [rdi + 32 * half]
    vpsrad  ymm3, ymm2, 31
    vpxor   ymm1, ymm1, ymm3            ; all ones to subtract
    vpxor   ymm3, ymm5, ymm1
    vpsubd  ymm3, ymm3, ymm1
    vpand   ymm3, ymm3, ymm0
    vpaddd  ymm2, ymm2, ymm3
    vmovdqu ymmword ptr [rdi + 32 * half], ymm2
    endm
    add     rax, 32
    add     rdi, rdx
    dec     ebp
    jnz     ref_row
ref_word_empty:
    add     ecx, 8
    cmp     ecx, 32
    jb      ref_word
ref_next_stripe:
    NEXT_STRIPE ref_stripe
    EPILOG
    ; As ref_loop, with the states of the contexts 1 and 2 in r11 and r13: a
    ; state is most often used again by the next sample, that would wait for it
    ; to go through memory. rsi: the decisions
ref_fast:
    mov     r11, qword ptr [r12 + C_MAG + 8]
    mov     r13, qword ptr [r12 + C_MAG + 16]
    xor     esi, esi
    align   16
ref_fast_loop:
    tzcnt   r14, rbx
    blsr    rbx, rbx
    bt      rdi, r14
    mov     rax, r11
    cmovc   rax, r13
    MQ_DECODE_STATE
    bt      rdi, r14
    cmovc   r13, rdx
    cmovnc  r11, rdx
    MQ_RENORM
    shlx    rbp, rbp, r14
    or      rsi, rbp
    test    rbx, rbx
    jnz     ref_fast_loop
    mov     qword ptr [r12 + C_MAG + 8], r11
    mov     qword ptr [r12 + C_MAG + 16], r13
    mov     qword ptr [r12 + S_V], rsi
    jmp     ref_word_decoded
ref_sparse:
    mov     rbx, qword ptr [r12 + rcx + S_M0]
    mov     r13, qword ptr [r12 + S_V]
ref_sparse_loop:
    tzcnt   r14, rbx
    blsr    rbx, rbx
    mov     edx, dword ptr [r12 + r14 * 4 + S_OFF]
    mov     eax, dword ptr [rdi + rdx]
    mov     ebp, eax
    sar     ebp, 31
    shrx    r15, r13, r14
    and     r15d, 1
    dec     r15d                        ; all ones if the decision is 0
    xor     ebp, r15d
    mov     r15d, dword ptr [r12 + S_HALF]
    xor     r15d, ebp
    sub     r15d, ebp
    add     eax, r15d
    mov     dword ptr [rdi + rdx], eax
    test    rbx, rbx
    jnz     ref_sparse_loop
    jmp     ref_word_empty
opj_t1_scan_refpass_x64 endp

; void opj_t1_scan_clnpass_x64(opj_t1_scan_t *s)
opj_t1_scan_clnpass_x64 proc frame
    PROLOG
cln_stripe:
    mov     rax, qword ptr [r12 + S_PLANEP]
    NEIGHBOURS
    vmovdqu ymm3, ymmword ptr [rax + P_VALID]
    vpor    ymm1, ymm1, ymmword ptr [rax + P_PI]
    vpandn  ymm1, ymm1, ymm3
    vmovdqu ymmword ptr [r12 + S_M0], ymm1  ; samples to decode
    ; the runs: columns of 4 samples without significant neighbours
    vpandn  ymm0, ymm0, ymm3
    vpsrlq  ymm2, ymm0, 1
    vpand   ymm0, ymm0, ymm2
    vpsrlq  ymm2, ymm0, 2
    vpand   ymm0, ymm0, ymm2
    vpand   ymm0, ymm0, ymmword ptr [row_0]
    vpsllq  ymm2, ymm0, 4
    vpsubq  ymm0, ymm2, ymm0
    vmovdqu ymmword ptr [r12 + S_M1], ymm0
    xor     ecx, ecx
    mov     qword ptr [r12 + S_CARRY], -1
cln_word:                               ; rcx: offset of the word
    mov     rbx, qword ptr [r12 + rcx + S_M0]
    test    rbx, rbx
    jz      cln_word_empty
    mov     rdi, qword ptr [r12 + rcx + S_M1]
    and     rdi, qword ptr [r12 + S_CARRY]  ; the runs of the word
    mov     qword ptr [r12 + S_G], rcx
    xor     eax, eax
    mov     qword ptr [r12 + S_NS], rax
    mov     rsi, qword ptr [r12 + S_FLAGP]
    lea     rsi, [rsi + rcx * 8]
    lea     rsi, [rsi + rcx * 8]
    mov     rax, qword ptr [r12 + S_DATA]
    lea     rax, [rax + rcx * 8]
    mov     qword ptr [r12 + S_WDATA], rax
    align   16
cln_loop:
    tzcnt   r14, rbx
    bt      rdi, r14
    jc      cln_run
    blsr    rbx, rbx
    movzx   eax, byte ptr [rsi + r14 * 2]
    movzx   r11d, byte ptr [rsi + r14 * 2 + 1]
    movzx   r13d, byte ptr [r12 + rax + S_LUTZC]
    and     eax, 0Fh
    or      r11d, eax
    movzx   r11d, byte ptr [r12 + r11 + S_LUTSC]
    MQ_DECODE
    test    ebp, ebp
    jnz     cln_sign
    test    rbx, rbx
    jnz     cln_loop
    jmp     cln_word_done
cln_run:
    ; Run mode. Consecutive runs decode to the most probable symbol 0 without
    ; renormalization as long as A stays above 8000h and C above 0: do as many
    ; of them at once, min(A - 8000h, C) / qeval.
    shrx    rax, rdi, r14
    not     rax
    tzcnt   rax, rax                    ; 4 * number of consecutive runs
    mov     rdx, r8
    shr     rdx, 48
    sub     edx, 8000h
    mov     rcx, r9
    shr     rcx, 48
    cmp     ecx, edx
    cmovb   edx, ecx
    imul    rdx, qword ptr [r12 + S_AGGREC]
    shr     rdx, 31
    shl     edx, 2
    cmp     edx, eax
    cmova   edx, eax                    ; 4 * number of them done
    mov     rcx, qword ptr [r12 + S_AGGQ]
    imul    rcx, rdx
    sub     r8, rcx
    sub     r9, rcx
    add     r14d, edx
    bzhi    rcx, rbx, r14
    xor     rbx, rcx
    cmp     edx, eax
    jb      cln_agg
    test    rbx, rbx
    jnz     cln_loop
    jmp     cln_word_done
cln_agg:                                ; the next one, in full
    mov     r13d, C_AGG
    MQ_DECODE
    mov     rax, qword ptr [r12 + C_AGG]
    mov     rdx, qword ptr [r12 + S_QMASK]
    and     rdx, rax
    shr     rdx, 2
    mov     qword ptr [r12 + S_AGGQ], rdx
    shr     rax, 32
    movzx   eax, al
    mov     rax, qword ptr [r12 + rax * 8 + S_REC]
    mov     qword ptr [r12 + S_AGGREC], rax
    test    ebp, ebp
    jnz     cln_agg_sample
    mov     eax, 0Fh
    shlx    rax, rax, r14
    andn    rbx, rax, rbx
    jnz     cln_loop
    jmp     cln_word_done
cln_agg_sample:
    mov     r13d, C_UNI
    MQ_DECODE
    lea     r14d, [r14 + rbp * 2]
    MQ_DECODE
    add     r14d, ebp                   ; the first significant sample
    mov     rax, -2
    shlx    rax, rax, r14
    and     rbx, rax
    movzx   r11d, byte ptr [r12 + S_LUTSC]
cln_sign:
    SET_SIGNIFICANT
    DECODE_SIGN
    ; not runs any more: its column and the next one
    mov     ecx, r14d
    and     ecx, 3Ch
    mov     eax, 0FFh
    shlx    rax, rax, rcx
    andn    rdi, rax, rdi
    test    rbx, rbx
    jnz     cln_loop
cln_word_done:
    mov     rcx, qword ptr [r12 + S_G]
    mov     rax, qword ptr [r12 + S_PLANEP]
    mov     rdx, qword ptr [r12 + S_NS]
    or      qword ptr [rax + rcx], rdx
    shr     rdx, 60
    neg     edx
    sbb     rax, rax                    ; -1 if there is one in the last column
    and     eax, 0Fh
    not     rax
    mov     qword ptr [r12 + S_CARRY], rax
    add     ecx, 8
    cmp     ecx, 32
    jb      cln_word
    NEXT_STRIPE cln_stripe
    EPILOG
cln_word_empty:
    mov     qword ptr [r12 + S_CARRY], -1
    add     ecx, 8
    cmp     ecx, 32
    jb      cln_word
    NEXT_STRIPE cln_stripe
    EPILOG
opj_t1_scan_clnpass_x64 endp

end
